"""Describe transfer to new rendered questions on untouched photographs."""

from collections import defaultdict
import sys
from statistics import fmean
from research.visual_dialogue import common as c
from . import study as s, recount, result, source

PLAN = "8b00c6634d7c812a9e78ee7469161a39bb97d92932a51a2844455e1250d9fa9d"


def properties(row):
    y = row["localization"]["intact"]["paired"]
    return {
        "iou": y["iou"],
        "product": y["product"],
        "answer": row["credit"]["intact"]["primary"],
        "both": float(y["both"]),
    }


def partition(train, val, measures):
    seen = {x["print"] for x in train}
    protected = {x["rgb"] for x in train}
    groups = {"new": [], "repeated": []}
    for i, (query, measurement) in enumerate(zip(val, measures, strict=True)):
        if (
            query["rgb"] in protected
            or query["rgb"] != measurement["image"]
            or query["ordinal"] != measurement["ordinal"]
            or measurement["ordinal"] != i
        ):
            raise ValueError("Unexpected photograph or measurement")
        groups["repeated" if query["print"] in seen else "new"].append(
            (query["print"], measurement)
        )
    if not all(groups.values()):
        raise ValueError("Expected nonempty partitions")
    return groups


def describe(inputs):
    rows = [x for _, x in inputs]
    table = defaultdict(list)
    for question, x in inputs:
        table[question].append(properties(x))
    summaries = {
        k: fmean(fmean(x[k] for x in group) for group in table.values())
        for k in properties(rows[0])
    }
    contrast = result.intervals(rows, result.contrast)
    error = recount.contrasts(
        [(x["image"], result.contrast(x)) for x in rows], contrast
    )
    return dict(
        questions=len(rows),
        images=len({x["image"] for x in rows}),
        prints=len(table),
        per_print=summaries,
        answers=result.answers(rows, s.FRAMES),
        intact=result.areas(rows, "intact"),
        paired=contrast,
        check=error,
    )


def main(verification, roster):
    start = c.start()
    dest = s.A / "questions.json"
    if dest.exists() or int(c.cost(start)["memory.max"]) > 4 << 30:
        raise RuntimeError("Check output and memory")
    plan = s.A / "questions.md"
    c.check(plan, PLAN)
    z = s.read("recount", verification)
    if not z["passed"] or z["photos"] != s.VALID:
        raise ValueError("Wait for full recount")
    r = s.read("result", z["result"])
    t = s.read("seal", r["seal"])
    if s.read("emit", t["emit"])["source"] != roster:
        raise ValueError("Unexpected roster")
    meta, train, val = source.sources(roster)
    groups = partition(train, val, c.consume(s.W / result.LEDGER, r["ledger"]))
    if len(groups["repeated"]) != meta["matching_question_pixels"]:
        raise ValueError("Source counts differ")
    scores = {k: describe(v) for k, v in groups.items()}

    def overall(fn):
        return sum(v["questions"] * fn(v) for v in scores.values()) / s.VALID

    error = max(v["check"] for v in scores.values())
    for name, row in r["areas"]["intact"].items():
        for key in ("iou", "area", "product"):
            error = max(
                error, abs(overall(lambda v: v["intact"][name][key]) - row[key])
            )
        for key in ("both", "misses", "blank", "full", "half"):
            if sum(v["intact"][name][key] for v in scores.values()) != row[key]:
                raise ValueError("Mask counts changed")
    for name, row in r["answers"].items():
        error = max(
            error, abs(overall(lambda v: v["answers"][name]["mean"]) - row["mean"])
        )
    if not error < 1e-10:
        raise ValueError("Failed aggregate check")
    files = c.pins(
        [
            s.R / (x + ".py")
            for x in ("questions", "study", "result", "recount", "source")
        ]
        + [s.path(x) for x in ("recount", "result", "source", "seal", "emit")]
        + [plan]
    )
    digest = c.save(
        dest,
        dict(
            stage="questions",
            bindings=files,
            recount=verification,
            source=roster,
            max_error=error,
            scores=scores,
            cost=c.cost(start),
        ),
    )
    print(digest, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
