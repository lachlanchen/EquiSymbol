"""Score both mixed presentations and both control channels. Pair by subject."""

import sys
import numpy as np

from equisymbol.visual_dialogue import volume, verified
from research.inline_glyphs import choose, traces, grade as old
from research.visual_focus import choose as prior
from research.visual_library import choose as vl
from research.visual_dialogue import common as c
from research.page_alphabet import seal as original
from . import study as s, seal, write


ARMS = tuple(write.CHANNELS) + ("page", "page_given")
COMPARE = (
    ("ink", "page"),
    ("ink", "ordinary"),
    ("ink", "fixed"),
    ("given", "fixed_given"),
    ("given", "shift"),
    ("given", "ink"),
    ("given", "page_given"),
    ("ordinary", "page"),
)


def exposure(rows):
    """Distinguish lookup coverage, prior locator training, and the present fits."""
    diag = c.read(prior.E / "result.json", verified.DIAGNOSIS)
    spec = c.read(prior.E / "fit.json", diag["fit"])
    origin = c.read(prior.SOURCE, spec["source"])
    index = set(c.read(prior.W / "names.json", origin["files"]["alphabet"]))
    info = c.read(prior.E / "training.json", spec["training"])
    assert info["bindings"][str(vl.E / "requests.json")] == prior.SHELF
    seen = vl.source(prior.SHELF, "fit")
    taught = choose.source(s.REQUESTS, "fit")
    assert len(seen) == info["families"] == 4096
    out = {}
    for k in choose.DOMAINS:
        group = [r for r in rows if r["pool"] == k]
        all_seen = {r["family"] for r in seen}
        heads = {c.identity(r["title"]) for r in seen}
        targets = {r["family"] for r in taught}
        out[k] = dict(
            selected=len(group),
            locator_family=sum(r["family"] in all_seen for r in group),
            locator_title=sum(c.identity(r["title"]) in heads for r in group),
            isolated_hanzi=sum(r["title"] in index for r in group),
            writer_family=sum(r["family"] in targets for r in group),
        )
    return out


def judge(row, ref, actual, earlier, book):
    assert (
        choose.project(ref) == row
        and traces.identity(row) == actual["source"] == earlier["source"]
    )
    old.verify_reference(ref, book)
    page = dict(rgb=row["image"], slots=row["rows"])
    measurements = []
    for q, new, base in zip(
        ref["questions"], actual["turns"], earlier["turns"], strict=True
    ):
        assert q["question"] == new["question"] == base["question"]
        methods = {}
        control = base["methods"]["page"]
        claims = dict(
            **new["claims"], page=control["actual"], page_given=control["supplied"]
        )
        for arm, claim in claims.items():
            right = claim is not None and page == claim["input"]
            if arm.endswith("given") or arm == "shift":
                assert right
            methods[arm] = dict(score=old.grade(q["pieces"], claim, right))
        measurements.append(
            dict(
                question=q["question"],
                zh=q["zh"],
                variant=q["variant"],
                methods=methods,
                same_title=base["title"]["packet"] == new["title"]["packet"],
                used_point=new["point"]["verification"]["route"] == "point",
            )
        )
    return dict(
        pool=row["pool"], rank=row["rank"], kind=ref["kind"], turns=measurements
    )


def summarize(rows):
    assert len({r["rank"] for r in rows}) == len(rows) == 64
    draw = np.random.Generator(np.random.PCG64(s.SEED)).integers(64, size=(s.DRAWS, 64))

    def ci(matrix):
        return np.quantile(matrix.mean(1)[draw].mean(1), [0.025, 0.975]).tolist()

    reports, arrays = {}, {}
    for arm in ARMS:
        report, y = old.summarize(rows, arm, "score")
        arrays[arm] = y
        reports[arm] = dict(**report, interval=ci(y))
    diffs = {}
    for a, b in COMPARE:
        p = arrays[a] - arrays[b]
        diffs[a + "_minus_" + b] = dict(
            gains=int((p > 0).sum()),
            losses=int((p < 0).sum()),
            mean=float(p.mean()),
            interval=ci(p),
        )
    qs = [q for r in rows for q in r["turns"]]
    return dict(
        arms=reports,
        contrasts=diffs,
        questions=len(qs),
        same_title=sum(q["same_title"] for q in qs),
        used_point=sum(q["used_point"] for q in qs),
    )


def decide(pools):
    primary = all(
        r["contrasts"]["ink_minus_page"]["interval"][0] > 0 for r in pools.values()
    )
    floors = all(
        r["arms"]["ink"]["paired"] >= 64
        and all(
            r["arms"]["ink"][control]["whole"] >= 32
            for control in ("type_only", "picture_only")
        )
        for r in pools.values()
    )
    heading = (
        pools["sign"]["contrasts"]["ink_minus_ordinary"]["interval"][0] > 0
        and pools["word"]["contrasts"]["ink_minus_ordinary"]["mean"] >= -0.05
    )
    physical = all(
        r["contrasts"]["ink_minus_fixed"]["interval"][0] > 0 for r in pools.values()
    )
    return dict(
        improved=primary,
        floors=floors,
        eligible=primary and floors,
        verified_heading=heading,
        physical=physical,
    )


def sources(pin):
    rows, answers = seal.reopen(pin)
    original_rows, earlier = original.reopen(s.CLOSED)
    assert rows == original_rows
    src = c.read(choose.SOURCE, s.REQUESTS)
    refs = c.consume(choose.DATA / "answers.jsonl.gz", src["files"]["answers"])
    return rows, answers, earlier, refs


def main(pin):
    start = s.begin("result")
    signed = s.read("sealed", pin)
    audit = s.earlier.read("recount", s.CONTROL)
    assert audit["passed"]
    bound = (
        signed["bindings"]
        | audit["bindings"]
        | s.bind(
            s.path("sealed"),
            s.earlier.path("recount"),
            s.earlier.path("sealed"),
            s.R / "grade.py",
            s.FULL / "seal.py",
            choose.R / "grade.py",
            prior.E / "training.json",
            prior.E / "fit.json",
            prior.R / "choose.py",
            prior.SOURCE,
            vl.E / "requests.json",
            vl.R / "choose.py",
        )
    )
    rows, answers, earlier, refs = sources(pin)
    with volume.library() as book:
        cases = [
            judge(r, q, x, y, book)
            for r, q, x, y in zip(rows, refs, answers, earlier, strict=True)
        ]
    report = {
        k: summarize([r for r in cases if r["pool"] == k]) for k in choose.DOMAINS
    }
    for key, rec in report.items():
        print(key, {k: r["paired"] for k, r in rec["arms"].items()}, flush=True)
        assert rec["arms"]["page"]["paired"] == audit["pairs"][key + "/actual/page"]
        assert (
            rec["arms"]["page_given"]["paired"]
            == audit["pairs"][key + "/supplied/page"]
        )
    s.publish(
        "result",
        start,
        bound,
        sealed=pin,
        earlier=s.CLOSED,
        recount=s.CONTROL,
        seed=s.SEED,
        draws=s.DRAWS,
        grades=c.rows(s.W / "grades.jsonl.gz", cases),
        by_domain=report,
        decision=decide(report),
        exposure=exposure(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
