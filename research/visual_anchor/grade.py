"""Keep question pairs together and require the correct name, pictures and stop."""

from collections import defaultdict, Counter
import sys
import numpy as np
from . import collect as r
from .collect import c, d


def grade(case, record, key):
    if not case["png"] == record["png"] == key["png"]:
        raise ValueError("different question")
    methods = {}
    for k, arm in record["arms"].items():
        packet = arm["answer"] or {}
        titled = arm["complete"] and arm["title"] == key["title"]
        ordered = packet.get("marks") == key["marks"]
        stopped = packet.get("stop") == "stop"
        methods[k] = dict(
            title=arm["title"],
            correct_title=titled,
            wrong_title=bool(arm["complete"] and not titled),
            opened=arm["status"] == "opened",
            complete=titled and ordered and stopped,
            ordered=ordered,
            stopped=stopped,
            packet=packet.get("packet"),
        )
    hit = record["find"]
    if hit["title"] is None:
        assert methods["global"] == methods["local"]
    return dict(
        **case, name=key["title"], source=key["source"], find=hit, methods=methods
    )


def stats(rows, rng):
    n = len(rows)
    groups = defaultdict(list)
    for x in rows:
        groups[x["pair"]].append(x)
    assert set(groups) == set(range(len(groups))) and len(groups) == rng.shape[1]
    m = n // len(groups)
    assert m in (2, 4)

    def count(name):
        correct = [x["methods"][name] for x in rows]
        outcomes = defaultdict(list)
        for x, arm in zip(rows, correct, strict=True):
            outcomes[x["pair"], x["lang"]].append(arm["complete"])
        assert len(outcomes) * 2 == n and all(len(t) == 2 for t in outcomes.values())
        return dict(
            **{
                k: sum(z[k] for z in correct)
                for k in (
                    "correct_title",
                    "wrong_title",
                    "complete",
                    "stopped",
                    "opened",
                    "ordered",
                )
            },
            both=sum(all(v) for v in outcomes.values()),
            first_miss=next(
                (t for t in rows if not t["methods"][name]["complete"]), None
            ),
        )

    def delta(x):
        return int(x["methods"]["global"]["complete"]) - int(
            x["methods"]["local"]["complete"]
        )

    diffs = [delta(x) for x in rows]
    y = np.array([sum(delta(x) for x in groups[j]) / m for j in range(len(groups))])
    ci = np.quantile(y[rng].mean(axis=1), [0.025, 0.975])
    return dict(
        questions=n,
        pairs=n // 2,
        counts={k: count(k) for k in r.ARMS},
        gains=diffs.count(1),
        losses=diffs.count(-1),
        change=float(y.mean()),
        interval=ci.tolist(),
        positions=sum(x["find"]["positions"] for x in rows),
        compared=sum(x["find"]["candidates"] for x in rows),
        status=Counter(x["find"]["state"] for x in rows),
        wrong_match=sum(
            x["find"]["title"] is not None and x["find"]["title"] != x["name"]
            for x in rows
        ),
        false_replacement=sum(
            x["find"]["title"] is not None
            and x["methods"]["local"]["correct_title"]
            and not x["methods"]["global"]["correct_title"]
            for x in rows
        ),
    )


def decisions(views):
    first = views["clean"]["both"]
    a = first["counts"]["global"]
    n = first["questions"]
    return dict(
        headings=a["correct_title"] * 10 >= 9 * n,
        answers=a["complete"] * 20 >= 17 * n,
        gain=first["interval"][0] > 0,
        modern=views["modern"]["both"]["interval"][0] >= -0.05,
    )


def run(pin):
    start = c.start()
    seal = c.read(r.SEAL, pin)
    report = r.verify(seal["emissions"])
    src = d.verify(report["src"])
    assert all(
        seal[key] == report[key]
        for key in ("bindings", "members", "questions", "files")
    )
    assert len(src["cases"]) == seal["questions"] == 6 * src["subjects"]
    output = c.consume(r.DEST / r.FILES[0], seal["files"][r.FILES[0]])
    keys = c.consume(d.W / "reference.jsonl.gz", src["reference"])
    rows = [grade(*row) for row in zip(src["cases"], output, keys, strict=True)]
    k = src["subjects"] // 2
    draws = np.random.Generator(np.random.PCG64(d.SEED)).integers(k, size=(10000, k))
    tables = {
        view: {
            lang: stats(
                [
                    x
                    for x in rows
                    if x["view"] == view and (lang == "both" or x["lang"] == lang)
                ],
                draws,
            )
            for lang in ("both", *d.PROMPTS)
        }
        for view in d.VIEWS
    }
    gates = decisions(tables)
    archive = c.rows(d.E / "grades.jsonl.gz", rows)
    doc = dict(
        freeze=pin,
        sources=report["src"],
        observations=archive,
        subjects=src["subjects"],
        metrics=tables,
        gates=gates,
        accepted=all(gates.values()),
        seed=d.SEED,
        cost=c.cost(start),
    )
    for key, q in tables.items():
        print(
            key,
            [v["complete"] for v in q["both"]["counts"].values()],
            q["both"]["interval"],
            q["both"]["status"],
        )
    print("grade", c.save(d.E / "result.json", doc), gates, doc["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
