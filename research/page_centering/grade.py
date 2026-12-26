"""Evaluate both the search and every resulting reply. Report failure, too."""

from collections import Counter
import sys
import numpy as np
from research.visual_dialogue import common as c, grade
from research.page_search import grade as earlier, seal as history
from equisymbol.visual_dialogue import page_centering as m
from . import study as s, seal

COLUMNS = (
    "raw",
    "dense",
    "unit",
    "reference",
    "adjusted",
    "given",
    "before",
    "written",
    "previous",
    "joint",
)
SUB = (
    ("adjusted", "raw"),
    ("adjusted", "unit"),
    ("adjusted", "reference"),
    ("joint", "previous"),
)
DRAWS = 10000


def old_records(sha):
    checked = s.base.read("recount", sha)
    assert sha == s.VERIFIED and checked["passed"]
    old = s.base.read("result", checked["result"])
    run = s.base.read("sealed", old["sealed"])
    writing = s.base.read("write", run["write"])
    assert writing["rank"] == s.PANEL
    return history.replay(writing)


def ledger(rows, answers):
    old, previous = old_records(s.VERIFIED)
    sources = earlier.prior()
    gold = earlier.references()
    for k, r in sorted(rows.items()):
        item, response = answers[k]
        old_q, old_a = previous[k]
        idx = item["original"]
        base = sources[idx]
        case, targets = gold[idx]
        assert idx == old_q["original"]
        assert (
            case["id"]
            == targets["id"]
            == response["id"]
            == base["id"]
            == old_a["id"]
            == item["id"]
        )
        assert (
            old_a["images"][1]
            == response["images"][1]
            == base["images"][1]
            == case["question_rgb"]
        )
        ref = targets["answers"]

        def accuracy(ans):
            return grade.rate(ans["record"], case, ref)["exact"]

        winners = dict(
            raw=r["raw"]["winner"],
            dense=old[k]["dense"]["winner"],
            adjusted=r["adjusted"]["winner"],
            unit=m.winner(r["unit"]),
            reference=m.winner(r["reference"]),
        )
        hits = {z: i == r["index"] for z, i in winners.items()}
        equal = old_q["found"] == item["found"]
        if equal:
            assert (
                old_a["input"] == response["input"]
                and old_a["images"] == response["images"]
            )
        assert hits["adjusted"] == (item["found"] == k[0]) and hits["raw"] == (
            old_q["found"] == k[0]
        )
        before = accuracy(old_a)
        written = accuracy(response)
        yield dict(
            pair=k[0],
            slot=k[1],
            id=item["id"],
            library=item["library"],
            winners=winners,
            **hits,
            previous=hits["raw"] and before,
            joint=hits["adjusted"] and written,
            given=accuracy(base),
            before=before,
            written=written,
            same=equal,
            same_marks=old_a["packet"] == response["packet"],
            same_trace=old_a["record"] == response["record"],
            style=r["style"],
            certified=r["proof"]["certified"],
            answer=response["packet"],
            agreed=winners["adjusted"] == winners["reference"],
        )


def describe(a, draws):
    n = len(a) // 2
    assert len(a) == 2 * n and all(
        x["pair"] == y["pair"] and (x["slot"], y["slot"]) == (0, 1)
        for x, y in zip(a[::2], a[1::2], strict=True)
    )
    measured = {}
    yes = {}
    for field in COLUMNS:
        z = np.asarray([r[field] for r in a]).reshape(n, 2)
        yes[field] = z.all(1).astype(int)
        row = dict(requests=int(z.sum()), pairs=int(yes[field].sum()))
        if field in a[0]["winners"]:
            pop = Counter((r["library"], r["winners"][field]) for r in a)
            row.update(maximum=max(pop.values()), pages=len(pop))
        measured[field] = row
    changes = {}
    for x, y in SUB:
        v = yes[x] - yes[y]
        lo, hi = np.quantile(v[draws].mean(1), [0.025, 0.975])
        changes[x + "-" + y] = dict(
            delta=float(v.mean()),
            lower=float(lo),
            upper=float(hi),
            gains=int((v > 0).sum()),
            losses=int((v < 0).sum()),
        )
    return dict(
        measured=measured,
        pages=n,
        changes=changes,
        shared=sum(r["same"] for r in a),
        packet_disagreement=sum(r["same"] and not r["same_marks"] for r in a),
        trace_disagreement=sum(r["same"] and not r["same_trace"] for r in a),
        styles=dict(Counter(r["style"] for r in a)),
        certified=sum(r["certified"] for r in a),
        agreed=sum(r["agreed"] for r in a),
    )


def summarize(data):
    start = 0
    matrix = []
    answer = {}
    ordered = []
    rng = np.random.default_rng(s.SEED + 1)
    for lib in s.FAMILIES:
        rows = [r for r in data if r["library"] == lib]
        n = len(rows) // 2
        z = rng.integers(n, size=(DRAWS, n))
        matrix.append(z + start)
        start += n
        ordered.extend(rows)
        answer[lib] = describe(rows, z)
    answer["pooled"] = describe(ordered, np.concatenate(matrix, axis=1))

    def lower(lib, key):
        return answer[lib]["changes"][key]["lower"]

    def retained(key):
        return all(answer[k]["changes"][key]["delta"] >= -0.05 for k in s.FAMILIES)

    found = (
        lower("pooled", "adjusted-raw") > 0
        and lower("zh", "adjusted-raw") > 0
        and retained("adjusted-raw")
    )
    written = lower("pooled", "joint-previous") > 0 and retained("joint-previous")
    kept = all(
        answer[k]["measured"]["joint"]["pairs"] * 2
        >= answer[k]["measured"]["given"]["pairs"]
        for k in s.FAMILIES
    )
    return dict(
        libraries=answer,
        search_pass=found,
        writing_pass=written,
        half=kept,
        recommend=found and written and kept,
    )


def main(pin):
    t = s.begin("result")
    closure = s.read("sealed", pin)
    assert closure["verified"]
    record = s.read("write", closure["write"])
    rows, answers = seal.replay(record)
    scored = list(ledger(rows, answers))
    result = summarize(scored)
    current = result["libraries"]["pooled"]["measured"]
    expected = {"raw": 109, "dense": 106, "given": 145, "previous": 65}
    assert all(current[k]["pairs"] == v for k, v in expected.items())
    bound = closure["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        c.R / "grade.py",
        s.base.path("recount"),
        s.base.R / "grade.py",
    )
    print(current, flush=True)
    s.publish(
        "result",
        t,
        bound,
        sealed=pin,
        verified=s.VERIFIED,
        seed=s.SEED + 1,
        draws=DRAWS,
        ledger=c.rows(s.GRADES, scored),
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
