"""Match every photographed candidate to the private reflow alignment after closure."""

from __future__ import annotations
from collections import Counter
import sys
import time
import numpy as np
from research.stream_gaiji import (
    PUBLIC,
    LOCAL,
    TRUTH,
    inputs,
    authenticate,
    language,
    tight,
    read,
    write,
    sha,
    cpu,
    receipt,
)
from research.stream_exam_kit import load_rows, save_rows
from research.grade_stream_print import verify
from research.grade_stream_inline import matches, count, clean_ink, summary
from research.emit_stream_gaiji import PANEL, PIN, OUT, RAW, ARMS, checked_files
from research.train_stream_script_switch import FIT

RESULT = PUBLIC / "result.json"
MODES = (*ARMS, "all", "all_tight")


def properties(a, truth, boxes):
    m = matches(truth, boxes)
    tp = count(m)
    integral = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    clean = count(clean_ink(integral, truth, boxes))
    return dict(
        tp=tp,
        pred=len(boxes),
        clean=clean,
        exact_order=bool(len(boxes) == len(truth) and m.diagonal().all()),
        fp=len(boxes) - tp,
        fn=len(truth) - tp,
    )


def check(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Require an external held output receipt")
    x = read(OUT)
    h = authenticate(PANEL)
    if (
        x["bindings"] != checked_files()
        or x["source"] != PANEL
        or x["gate"] != PIN
        or sha(FIT) != PIN
        or x["n"] != h["totals"]["pages"]
        or x["cost"]["swap_bytes"]
        or sha(RAW) != x["archive"]
    ):
        raise ValueError("wrong frozen panel")
    # Authenticate both real outputs and their original pixels before reading any target.
    _, joint = language()
    rows = list(load_rows(RAW, x["archive"]))
    levels = read(FIT)["levels"]
    for (addr, img), r in zip(inputs(PANEL), rows, strict=True):
        if any(addr[k] != r[k] for k in addr) or set(r["arms"]) != set(ARMS):
            raise ValueError("incomplete observation")
        pick = "regions" if r["probability"] >= 0.5 else "contrast"
        if r["selected"] != pick or r["arms"][pick] != r["arms"]["switch"]:
            raise ValueError("switch drift")
        for k in ["regions", "contrast"]:
            verify(joint, img, r["arms"][k], levels[k])
        verify(joint, img, r["all"], 1.0)
        assert len(r["positions"]) == len(r["arms"]["switch"]["marks"])
        assert r["slots"] == len(r["origins"]) == len(r["bounds"])
        assert r["positions"] == [i for i, x in enumerate(r["origins"]) if x is None]
    if sha(TRUTH) != h["private_truth"]:
        raise ValueError("alignment")
    return h, rows, read(TRUTH)


def main(pin):
    t = time.perf_counter()
    cg = cpu()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    study, rows, keys = check(pin)
    first = {}
    grades = []
    for (addr, image), r, g in zip(inputs(PANEL), rows, keys, strict=True):
        if any(g[k] != addr[k] for k in addr):
            raise ValueError("image drift")
        a = np.asarray(image)
        truth = [tight(a, b) for b in g["rects"]]
        assert truth == g["gold"] and all(truth)
        boxes = {k: [m["box"] for m in z["marks"]] for k, z in {**r["arms"], "all": r["all"]}.items()}
        boxes["all_tight"] = [v for b in boxes["all"] if (v := tight(a, b)) is not None]
        marks = {k: properties(a < 180, truth, rects) for k, rects in boxes.items()}
        if truth:
            for k, v in marks.items():
                for tag, test in [("miss", v["fn"]), ("hit", v["tp"]), ("extra", v["fp"])]:
                    if test:
                        first.setdefault(
                            k + "_" + tag,
                            dict(file=g["group"], index=g["paragraph"], id=g["id"], sha=g["source"]),
                        )
        elif marks["switch"]["pred"]:
            first.setdefault(
                "negative", dict(file=g["group"], index=g["paragraph"], id=g["id"], sha=g["source"])
            )
        grades.append(dict(id=r["id"], has=bool(truth), group=g["group"], total=len(truth), arms=marks))
    totals = {k: summary(grades, k) for k in MODES}
    x = totals["switch"]
    decision = dict(
        eligible=study["eligible"],
        switch=x["f1"] >= 0.80,
        negative=x["marked_negative"] * 10 <= x["negative"],
    )
    ledger = save_rows(LOCAL / "scores.jsonl.gz", grades)
    write(
        RESULT,
        dict(
            freeze=pin,
            script=sha(__file__),
            counts=study["totals"],
            readers=Counter(r["selected"] for r in rows),
            arms=totals,
            decision=decision,
            passed=all(decision.values()),
            examples=first,
            per_source={
                k: {a: summary([g for g in grades if g["group"] == k], a) for a in MODES}
                for k in sorted({g["group"] for g in grades})
            },
            grades=ledger,
            cost=receipt(cg, t),
        ),
    )
    print(
        "graded", sha(RESULT), decision, [(k, y["tp"], y["clean"], y["fp"]) for k, y in totals.items()]
    )


if __name__ == "__main__":
    main(sys.argv[1])
