"""After closure, compare search alone, writing alone and their intersection."""

from collections import Counter
import sys
import numpy as np

from research.ink_prediction import audit, emit
from research.visual_dialogue import common as c, prepare, grade
from . import seal, study as s

PAST = "7d7dde1d590213b77a22ff86b59bf4ff0efa2ede74ff09b11f8732818228c244"
SEED = 1200783
GRADE = s.W / "grade.jsonl.gz"


def prior():
    run = s.old.read("emit-ink", PAST)
    assert (
        run["arm"] == "ink"
        and run["bindings"][str(s.old.path("fit-ink"))] == seal.write.INK
    )
    with prepare.Planes("panel", s.old.REPLAY) as cache:
        return {
            item["row"]: item
            for item in audit.walk(cache, emit.RETENTION, run, pictures=True)
            if item["task"] in ("reading", "book") and item["view"] == seal.write.MODE
        }


def references():
    old = c.closed("panel.json", s.old.CASES)
    f = "references.jsonl.gz"
    return list(
        zip(c.roster(s.old.CASES), c.consume(c.W / f, old["private"][f]), strict=True)
    )


def rank(record, expected):
    scores = record["scores"]
    best = max(scores)
    i = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    assert i[0] == record["winner"]
    r = i.index(expected) + 1
    return dict(rank=r, hit=r == 1, first5=r <= 5, ties=scores.count(best) > 1)


def combined(rows, db, earlier, cases):
    assert len(earlier) == len(db) == len(rows) == 640
    for key in sorted(rows):
        row = rows[key]
        item, reply = db[key]
        j = item["original"]
        before = earlier[j]
        case, answers = cases[j]
        assert answers["id"] == reply["id"] == case["id"] == before["id"]
        assert before["images"] == [case["page_rgb"], case["question_rgb"]]
        assert reply["images"][1] == case["question_rgb"]
        view = {k: rank(row[k], row["index"]) for k in s.READERS}
        matched = before["images"] == reply["images"]
        found = item["pair"] == item["found"]
        assert found == view["packed"]["hit"]
        old = grade.rate(before["record"], case, answers["answers"])
        current = grade.rate(reply["record"], case, answers["answers"])
        yield dict(
            pair=item["pair"],
            slot=item["slot"],
            library=item["library"],
            id=item["id"],
            correct_source=found,
            photos_equal=matched,
            input_equal=reply["input"] == before["input"],
            path_equal=reply["marks"] == before["marks"],
            packet_equal=reply["packet"] == before["packet"],
            action_equal=reply["record"] == before["record"],
            rank=view,
            certificate=row["certificate"]["passed"],
            same_page=row["dense"]["winner"] == row["packed"]["winner"],
            before=old,
            after=current,
            correct=old["exact"],
            written=current["exact"],
            joint=found and current["exact"],
            answer=reply["packet"],
            prior=before["packet"],
        )


def summarize(rows):
    assert len(rows) % 2 == 0 and all(
        a["pair"] == b["pair"] and a["slot"] == 0 and b["slot"] == 1
        for a, b in zip(rows[::2], rows[1::2])
    )
    photos = [x for x in rows if x["photos_equal"]]
    count = {}
    units = {}
    for k in s.READERS:
        values = [x["rank"][k] for x in rows]
        count[k] = {d: sum(y[d] for y in values) for d in ("hit", "first5", "ties")}
        count[k]["mrr"] = sum(1 / y["rank"] for y in values) / len(rows)
        units[k] = (
            np.asarray([y["hit"] for y in values], dtype=np.int8).reshape(-1, 2).prod(1)
        )
        count[k]["pairs"] = int(units[k].sum())
    for k in ("correct", "written", "joint"):
        vals = [x[k] for x in rows]
        units[k] = np.asarray(vals, dtype=np.int8).reshape(-1, 2).prod(1)
        count[k] = dict(hit=sum(vals), pairs=int(units[k].sum()))
    same = {
        k: sum(x[k] for x in photos)
        for k in ("input_equal", "path_equal", "packet_equal", "action_equal")
    }
    transitions = {
        k: dict(
            gain=int(((units["packed"] == 1) & (units[k] == 0)).sum()),
            loss=int(((units["packed"] == 0) & (units[k] == 1)).sum()),
        )
        for k in s.READERS[1:]
    }
    return (
        dict(
            queries=len(rows),
            pages=len(rows) // 2,
            measures=count,
            certified=sum(x["certificate"] for x in rows),
            dense_agree=sum(x["same_page"] for x in rows),
            identical_inputs=len(photos),
            repeated=same,
            exchanges=transitions,
            stops=dict(Counter(x["after"]["stop"] for x in rows)),
        ),
        units,
    )


def survey(data):
    report = {}
    rng = np.random.default_rng(SEED)
    sample = {}
    sizes = []
    metrics = []
    for block in s.FAMILIES:
        rows = [r for r in data if r["library"] == block]
        report[block], units = summarize(rows)
        n = len(rows) // 2
        sizes.append(n)
        pick = rng.integers(n, size=(10000, n))
        for k in s.READERS[1:]:
            v = units["packed"] - units[k]
            sample.setdefault(k, []).append(v[pick].sum(1))
        metrics.append(units)
    assert sizes == [128, 128, 64]
    report["pooled"], _ = summarize(data)
    interp = {}
    for k, group in sample.items():
        delta = sum(int((u["packed"] - u[k]).sum()) for u in metrics)
        ends = np.quantile(sum(group) / sum(sizes), [0.025, 0.975])
        interp["packed-" + k] = dict(
            mean=delta / sum(sizes), lower=float(ends[0]), upper=float(ends[1])
        )
    meets = {
        k: interp["packed-" + k]["lower"] > floor
        for k, floor in (("dense", -0.05), ("direct", 0), ("initial", 0))
    }
    enough = {}
    for k in s.FAMILIES:
        v = report[k]["measures"]
        enough[k] = (
            v["correct"]["pairs"] > 0
            and v["joint"]["pairs"] * 2 >= v["correct"]["pairs"]
        )
    return dict(
        libraries=report,
        paired=interp,
        conditions=meets,
        writing=enough,
        retrieval_pass=all(meets.values()),
        joint_pass=all(enough.values()),
    )


def main(pin):
    t = s.begin("result")
    closure = s.read("sealed", pin)
    assert closure["verified"]
    record = s.read("write", closure["write"])
    bound = closure["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        c.R / "grade.py",
        s.old.R / "audit.py",
        s.old.path("emit-ink"),
    )
    ranks, answers = seal.replay(record)
    panel = list(combined(ranks, answers, prior(), references()))
    out = survey(panel)
    assert sum(r["correct"] for r in panel) > 0
    assert out["libraries"]["book"]["measures"]["correct"]["pairs"] == 45
    assert out["libraries"]["pooled"]["measures"]["correct"]["pairs"] == 145
    s.publish(
        "result",
        t,
        bound,
        sealed=pin,
        ledger=c.rows(GRADE, panel),
        seed=SEED,
        resamples=10000,
        **out,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
