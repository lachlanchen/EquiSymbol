"""Sensitivity on the published 513-article bilingual roster, never promotion data."""

import sys
from time import perf_counter
from research import screen_stream_shaped as scan, grade_stream_page_quotation as grade
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

OUTPUT = scan.panel.PUBLIC / "sensitivity.json"
PLAN = "50e4a5103b5dd38c5512bd23450357c1fb4fc426e163c75984d9dcb66857f1d5"
REPORT = "61bd95e3598792443d2ddb503f0fb53e32754a12075bb2c8f73217ce8caea9f6"


def evaluate(pin):
    start = perf_counter()
    root = cpu()
    if not __debug__ or not pin or sha(grade.OUT) != pin or sha(scan.RECEIPT) != REPORT:
        raise ValueError("Require original signed result and overlap report")
    if sha(scan.panel.PUBLIC / "enrollment.md") != PLAN or OUTPUT.exists():
        raise ValueError("Preserve original rule and results")
    overlap = read(scan.RECEIPT)
    assert overlap["bindings"] == scan.authorize(scan.SIGNED)
    assert sha(scan.CLOSED) == overlap["witnesses"]
    fixed = read(grade.OUT)
    assert all(sha(k) == v for k, v in fixed["code"].items())
    assert sha(grade.LEDGER) == fixed["ledger"] and sha(grade.trial.FREEZE) == fixed["freeze"]
    flags = read(scan.CLOSED)["flags"][-513:]
    original = scan.panel.prior.inputs(scan.panel.LENS)
    assert scan.cohort(original, flags) == overlap["earlier"]
    results = list(load_rows(grade.LEDGER, fixed["ledger"]))
    assert len(results) == 3078 and sum(flags) == 41
    for i, row in enumerate(results):
        r = original[i // 6]
        assert r["language"] == row["lang"] and r["track"] == row["task"]
        assert row["doc"] == i // 6 and row["slot"] == i % 2
    strata = {"no_run": {}, "shared_run": {}}
    for lang in ("en", "zh"):
        mixed = [r for r in results if r["lang"] == lang and r["view"] == "mixed"]
        total = grade.summarize(mixed)
        assert total == fixed["results"]["all"][lang]["mixed"]
        for tag, hit in zip(strata, (False, True), strict=True):
            group = [r for r in mixed if flags[r["doc"]] == hit]
            strata[tag][lang] = dict(mixed=grade.summarize(group))
        for arm, counts in total["measures"].items():
            for key, n in counts.items():
                if key != "mean_iou":
                    assert sum(x[lang]["mixed"]["measures"][arm][key] for x in strata.values()) == n
    result = dict(
        protocol=PLAN,
        source=REPORT,
        primary=pin,
        ledger=fixed["ledger"],
        strata=strata,
        rule_on_filtered=grade.decide(strata["no_run"]),
        seed=grade.SEED,
        draws=grade.DRAWS,
        code=sha("research/score_stream_page_overlap.py"),
        cost=receipt(root, start),
    )
    assert result["cost"]["seconds"] < 5400 and not result["cost"]["swap_bytes"]
    write(OUTPUT, result)
    print(sha(OUTPUT), result["rule_on_filtered"], result["cost"], flush=True)


if __name__ == "__main__":
    evaluate(sys.argv[1])
