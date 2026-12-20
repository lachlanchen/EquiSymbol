"""Grade complete replies after the joint two-writer, one-opener release verified."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import reattach as vis
from . import choose as d, traces, capture

SEED = 1200370
REPEAT = 10000
FREE = ("broad", "specific")
TASKS = (*FREE, "intervention")
RESULT = d.E / "result.json"


def normalize(s):
    return "".join(c.normalize(s).split())


def grade(view, truth, *, source=True):
    """A supplied first mark earns no success on its own."""
    a = view["answer"]
    if a is None:
        return dict(
            open=False,
            clean=False,
            pictures=[],
            addresses=[],
            captions=[],
            ink=False,
            exact=False,
            stop="miss",
            choices=0,
            match_items=0,
            targets=len(truth),
            extras=0,
        )
    rec = a["record"]
    marks = []
    names = []
    valid = True
    for p in rec["parts"]:
        if "mark" in p:
            marks.append(p["mark"])
            names.append("")
        elif p["text"] is None:
            valid = False
        elif not marks:
            valid &= not normalize(p["text"])
        else:
            names[-1] += normalize(p["text"])
    ids = [view["page"]["slots"].index(m) + 1 for m in marks]
    clean = rec["stop"] in c.STOP and rec["valid"]
    right = bool(clean and source and marks == [x["mark"] for x in truth])
    hits = sum(
        m == t["mark"] and name == normalize(t["text"])
        for m, name, t in zip(marks, names, truth)
    )
    exact = bool(right and valid and hits == len(truth))
    return dict(
        open=bool(source),
        clean=clean,
        pictures=marks,
        addresses=ids,
        captions=names,
        ink=right,
        exact=exact,
        stop=rec["stop"],
        choices=len(rec["feedback"]) - int(view["forced"] is not None),
        match_items=hits if source else 0,
        targets=len(truth),
        extras=max(0, len(marks) - len(truth)),
    )


def one(source, turn, idx, truth):
    q = source["questions"][idx]
    assert q["question"] == turn["question"] and idx == turn["index"]
    if idx in traces.GIVEN:
        assert [x["mark"] for x in truth] == q["supplied"]
    seen = defaultdict(list)
    given = next(x["page"] for x in turn["views"] if x["kind"] == "supplied")
    assert given["rgb"] == source["images"][0] and given["slots"] == source["rows"]
    for item in turn["views"]:
        kind = item["kind"]
        if item["forced"] is not None:
            pos = q["supplied"].index(item["forced"])
            gold = [truth[pos]]
        else:
            gold = truth
        opened = kind != "actual" or item["page"] == given
        seen[kind].append(grade(item, gold, source=opened))
    result = {}
    for k, x in seen.items():
        assert len(x) == (2 if idx in traces.GIVEN else 1)
        result[k] = dict(
            complete=all(y["exact"] for y in x),
            ink=all(y["ink"] for y in x),
            open=all(y["open"] for y in x),
            items=x,
        )
    return result


def join(source, records, truth):
    for i, (x, y) in enumerate(zip(source, truth, strict=True)):
        assert x["rank"] == y["rank"] and len(y["targets"]) == 6
        for j, (q, labels) in enumerate(zip(x["questions"], y["targets"], strict=True)):
            row = dict(
                family=x["family"],
                rank=x["rank"],
                pool=x["pool"],
                lang=q["lang"],
                task=q["task"],
                query=j,
            )
            row["arms"] = {
                k: one(x, records[k][i]["turns"][j], j, labels) for k in vis.ARMS
            }
            yield row


def interval(v):
    d = np.asarray(v, np.float64)
    assert len(d) > 0
    idx = np.random.Generator(np.random.PCG64(SEED)).integers(
        len(d), size=(REPEAT, len(d))
    )
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return dict(
        n=len(d),
        mean=float(d.mean()),
        lower=float(lo),
        upper=float(hi),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        ties=int((d == 0).sum()),
    )


def summarize(rows, task):
    families = defaultdict(list)
    for x in rows:
        families[x["family"]].append(x)
    assert len(families) == 64 and all(
        len(v) == 2 and {x["lang"] for x in v} == {"en", "zh"}
        for v in families.values()
    )
    metrics = {}
    d = {}
    ci = {}
    for k in vis.ARMS:
        metrics[k] = {}
        for view in traces.FEEDBACK if task == "intervention" else traces.VIEWS:
            seq = [x["arms"][k][view] for x in rows]
            items = [z for a in seq for z in a["items"]]
            both = np.array(
                [
                    sum(x["arms"][k][view]["complete"] for x in group) / 2
                    for group in families.values()
                ]
            )
            d[k, view] = both
            metrics[k][view] = dict(
                family=float(both.mean()),
                n=len(seq),
                right=sum(a["complete"] for a in seq),
                both_languages=int(sum(both == 1)),
                opened=sum(a["open"] for a in seq),
                pictures=sum(a["ink"] for a in seq),
                complete_by_language={
                    lang: sum(
                        x["arms"][k][view]["complete"]
                        for x in rows
                        if x["lang"] == lang
                    )
                    for lang in ("en", "zh")
                },
                answers=len(items),
                singles=sum(r["exact"] for r in items),
                stops=Counter(r["stop"] for r in items),
                decisions=sum(r["choices"] for r in items),
                clean=sum(r["clean"] for r in items),
                extra_originals=sum(r["extras"] for r in items),
                matched_items=sum(r["match_items"] for r in items),
                targets=sum(r["targets"] for r in items),
            )
            if k == "return":
                ci[view] = interval(both - d["address", view])
        ci[k + "/displacement"] = interval(d[k, "supplied"] - d[k, "displaced"])
        if task in FREE:
            ci[k + "/rotation"] = interval(d[k, "rotated"] - d[k, "supplied"])
            ci[k + "/lookup"] = interval(d[k, "actual"] - d[k, "supplied"])
            ref = [x["arms"][k]["supplied"]["items"][0] for x in rows]
            alt = [x["arms"][k]["rotated"]["items"][0] for x in rows]
            metrics[k]["rotation"] = dict(
                same_pictures=sum(
                    u["pictures"] == v["pictures"]
                    for u, v in zip(ref, alt, strict=True)
                ),
                changed_numbers=sum(
                    u["addresses"] != v["addresses"]
                    for u, v in zip(ref, alt, strict=True)
                ),
                exact_both=sum(
                    u["exact"] and v["exact"] for u, v in zip(ref, alt, strict=True)
                ),
            )
        shift = metrics[k]["shift"] = {}
        for field in ("pictures", "addresses", "captions"):
            shift[field] = sum(
                a[field] != z[field]
                for x in rows
                for a, z in zip(
                    x["arms"][k]["supplied"]["items"],
                    x["arms"][k]["displaced"]["items"],
                    strict=True,
                )
            )
    return dict(metrics=metrics, paired=ci)


def decision(data):
    effects = {}
    for pool, tasks in data.items():
        for task in ("broad", "intervention"):
            effects[f"{pool}/{task}/comparison"] = (
                tasks[task]["paired"]["supplied"]["lower"] > 0
            )
        effects[f"{pool}/broad/rotation"] = (
            tasks["broad"]["paired"]["return/rotation"]["lower"] > -0.05
        )
        effects[f"{pool}/intervention/shift"] = (
            tasks["intervention"]["paired"]["return/displacement"]["lower"] > 0
        )
    useful = {}
    minimum = {}
    for arm in vis.ARMS:
        free = [
            tasks[t]["metrics"][arm]["actual"]["family"]
            for tasks in data.values()
            for t in FREE
        ]
        rotated = [
            tasks["broad"]["metrics"][arm]["rotated"]["family"]
            for tasks in data.values()
        ]
        minimum[arm] = min(free)
        useful[arm] = min(free + rotated) > 0.5
    improved = all(effects.values())
    if not any(useful.values()):
        preferred = max(vis.ARMS, key=minimum.get)
    elif useful["return"] and (improved or not useful["address"]):
        preferred = "return"
    else:
        preferred = "address"
    return dict(
        effects=effects,
        improved=improved,
        end_to_end_minimum=minimum,
        practical=useful,
        choice=preferred,
        qualified=useful[preferred],
    )


def run(pin):
    start = c.start()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    sealed, cases, records = capture.reopen(pin)
    # The reference ledger is not opened until both complete releases replay.
    src = c.read(d.SOURCE, sealed["requests"])
    gold = c.consume(d.DATA / "references.jsonl.gz", src["files"]["references"])
    rows = list(join(cases, records, gold))
    assert len(rows) == 768
    digest = c.rows(d.W / "grades.jsonl.gz", rows)
    assert list(c.consume(d.W / "grades.jsonl.gz", digest)) == rows
    data = {
        p: {
            t: summarize([x for x in rows if x["task"] == t and x["pool"] == p], t)
            for t in TASKS
        }
        for p in ("sign", "word")
    }
    files = {
        **sealed["bindings"],
        str(capture.SEAL): pin,
        **{str(traces.locations(k)[0]): h for k, h in sealed["releases"].items()},
    }
    c.verify(files)
    obj = dict(
        bindings=files,
        freeze=pin,
        requests=sealed["requests"],
        seed=SEED,
        repeats=REPEAT,
        records=digest,
        domains=data,
        decision=decision(data),
        cost=c.cost(start),
    )
    print("result", c.save(RESULT, obj), obj["decision"], obj["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
