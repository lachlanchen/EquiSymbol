"""Score intact ordered streams and matched changes of a single printed cell."""

from collections import Counter, defaultdict
import sys
import numpy as np
from . import collect as r
from .collect import c, d


def compare(q, row, ref):
    if not q["png"] == row["png"] == ref["png"]:
        raise ValueError("Unexpected photograph")
    res = dict(**q, head=ref["title"], art=ref["source"], arms={})
    point = row["focus"]["expanded"]["point"]
    err = max(
        abs(float(point[t]) - p)
        for t, p in zip(("x", "y"), ref["location"], strict=True)
    )
    res.update(
        error=err, accepted=point["accepted"], located=point["accepted"] and err <= 5
    )
    for name in r.ARMS:
        arm = row["arms"][name]
        reply = arm["answer"]
        opened = arm["status"] == "opened"
        stop = reply["stop"] if reply else "absent"
        marks = reply["marks"] if reply else []
        heading = arm["complete"] and arm["title"] == ref["title"]
        ordered = marks == ref["marks"]
        success = stop == "stop" and ordered
        res["arms"][name] = dict(
            title=arm["title"],
            heading=heading,
            opened=opened,
            stop=stop,
            # The ranking uses quotation, without extra credit for a guessed title.
            success=success,
            correct_page_and_answer=success and heading,
            fields_right=sum(x == y for x, y in zip(marks, ref["marks"])),
            sequence=ordered,
            used_address=name in row["focus"]
            and bool((row["focus"][name]["match"] or {}).get("title")),
            packet=reply["packet"] if reply else None,
        )
    return res


def stats(rows, draws):
    all_counts = {}
    sizes = len(rows)
    paired = {}
    for arm in r.ARMS:
        a = [x["arms"][arm] for x in rows]
        sets = defaultdict(dict)
        for x, item in zip(rows, a, strict=True):
            sets[x["pair"], x["lang"]][x["side"]] = item["success"]
        assert all(set(pair) == {0, 1} for pair in sets.values())
        v = sorted({x["pair"] for x in rows})
        assert v == list(range(draws.shape[1]))
        paired[arm] = (
            np.array(
                [
                    sum(x["arms"][arm]["success"] for x in rows if x["pair"] == k)
                    for k in v
                ],
                dtype=float,
            )
            * len(v)
            / sizes
        )
        first_bad = next((i for i, x in enumerate(a) if not x["success"]), None)
        all_counts[arm] = dict(
            **{
                f: sum(x[f] for x in a)
                for f in (
                    "heading",
                    "opened",
                    "sequence",
                    "success",
                    "correct_page_and_answer",
                    "fields_right",
                    "used_address",
                )
            },
            stops=Counter(x["stop"] for x in a),
            both=sum(all(x.values()) for x in sets.values()),
            first_miss=rows[first_bad] if first_bad is not None else None,
        )
    delta = {}
    for arm, x in paired.items():
        if arm == "expanded":
            continue
        diff = paired["expanded"] - x
        dist = diff[draws].mean(axis=1)
        delta[arm] = dict(
            mean=float(diff.mean()),
            ci=np.quantile(dist, [0.025, 0.975]).tolist(),
            gains=sum(
                y["arms"]["expanded"]["success"] and not y["arms"][arm]["success"]
                for y in rows
            ),
            losses=sum(
                y["arms"][arm]["success"] and not y["arms"]["expanded"]["success"]
                for y in rows
            ),
        )
    return dict(
        counts=all_counts,
        questions=sizes,
        pairs=sizes // 2,
        delta=delta,
        located=sum(x["located"] for x in rows),
        accepted=sum(x["accepted"] for x in rows),
    )


def run(pin):
    clock = c.start()
    seal = c.read(r.SEAL, pin)
    rec = r.verify(seal["emissions"])
    src = d.verify(rec["src"])
    assert (
        rec["bindings"] == seal["bindings"]
        and rec["files"] == seal["files"]
        and rec["questions"] == seal["questions"] == len(src["cases"])
    )
    dest = d.E / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    replies = c.consume(r.DEST / r.FILES[0], rec["files"][r.FILES[0]])
    key = c.consume(d.W / "reference.jsonl.gz", src["reference"])
    rows = [compare(*x) for x in zip(src["cases"], replies, key, strict=True)]
    k = src["subjects"] // 2
    draws = np.random.Generator(np.random.PCG64(d.SEED)).integers(k, size=(10000, k))
    metrics = {}
    for view in d.VIEWS:
        group = [row for row in rows if row["view"] == view]
        metrics[view] = {
            "all": stats(group, draws),
            **{
                lang: stats([r for r in group if r["lang"] == lang], draws)
                for lang in d.PROMPTS
            },
        }
        print(view, [metrics[view]["all"]["counts"][a]["success"] for a in r.ARMS])
    old = metrics["ancient"]["all"]
    modern = metrics["modern"]["all"]
    decision = dict(
        three_quarters=old["counts"]["expanded"]["success"] * 4 >= old["questions"] * 3,
        historical=old["delta"]["print"]["ci"][0] > 0,
        retention=modern["delta"]["print"]["ci"][0] >= -0.05,
    )
    out = dict(
        freeze=pin,
        emissions=seal["emissions"],
        src=rec["src"],
        locator=rec["locator"],
        base=rec["base"],
        subjects=k * 2,
        metrics=metrics,
        decision=decision,
        accepted=all(decision.values()),
        grades=c.rows(d.E / "grades.jsonl.gz", rows),
        cost=c.cost(clock),
    )
    print("result", c.save(dest, out), decision, out["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
