"""Reconstruct transitions on the previous cohort, evaluate additional negatives separately."""

from collections import defaultdict
import math
import sys
from time import perf_counter

from research.emit_stream_series_gate import FREEZE, SCORES, binding, PANELS
from research.train_stream_series_gate import (
    load,
    DETAIL,
    PUBLIC,
    verify,
    sha,
    write,
    cpu,
    receipt,
    groups,
)
from research.grade_stream_rubbing_gate import closed as previous, check, report, REPORT
from research.stream_exam_kit import load_rows

ORIGINAL = "cfd862814ed322aba016081ce5c0f7c5f6f009a9d0355f5f676c2073170e8023"
RESULT = PUBLIC / "result.json"


def closed(pin):
    release = verify(FREEZE, pin)
    gate, info = load(release["fit"])
    train = verify(DETAIL, info["train"])
    if not info["eligible"] or release["code"] != binding():
        raise ValueError("procedure")
    panels = defaultdict(list)
    for v in load_rows(SCORES, release["rows"]):
        group = panels[v["panel"]]
        if (
            v["ordinal"] != len(group)
            or v["decision"] != (v["score"] >= gate.minimum)
            or not math.isfinite(v["score"])
        ):
            raise ValueError("changed observation")
        group.append(v)
    if {k: len(v) for k, v in panels.items()} != release["counts"]:
        raise ValueError("omitted cases")
    extra = panels.pop("additional")
    if {k: len(v) for k, v in panels.items()} != PANELS:
        raise ValueError("changed panel")
    return panels, train, extra


def run(pin):
    start = perf_counter()
    group = cpu()
    if RESULT.exists():
        raise FileExistsError("preserve original")
    a = verify(REPORT, ORIGINAL)
    old, seen = previous(a["freeze"])
    if check(old, seen) != a["panels"]:
        raise ValueError("original comparison changed")
    new, train, extra = closed(pin)
    compare = {}
    blocked = {r["signature"] for r in train}
    for k, items in new.items():
        matrix = [[0, 0], [0, 0]]
        for first, second in zip(old[k], items, strict=True):
            assert all(
                first[field] == second[field] for field in ["key", "role", "ordinal", "signature"]
            )
            blocked.add(second["signature"])
            matrix[int(first["decision"])][int(second["decision"])] += 1
        compare[k] = matrix
    past = {h for _, row in groups("test") for h in row["inputs"]}
    observed = set()
    for item in extra:
        if item["signature"] in blocked or past.intersection(item["inputs"]):
            raise ValueError("repeated picture")
        blocked.add(item["signature"])
        observed.update(item["inputs"])
    if observed.intersection(h for r in train for h in r.get("inputs", [])):
        raise ValueError("repeated training shape")
    observations = check(new, train)
    score = report(extra, "additional")
    passed = all(v["passed"] for v in observations.values()) and score["rate"] <= 0.01
    write(
        RESULT,
        dict(
            earlier=ORIGINAL,
            freeze=pin,
            panels=observations,
            transitions=compare,
            additional=score,
            unique_extra_glyphs=len(observed),
            material_only=passed,
            code=sha(__file__),
            cost=receipt(group, start),
        ),
    )
    print(sha(RESULT), passed, {k: v["active"]["role"] for k, v in observations.items()}, score["role"])


if __name__ == "__main__":
    run(*sys.argv[1:])
