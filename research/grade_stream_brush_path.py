"""Recheck all physical addresses and reuse the original stratified comparisons."""

import sys
import time
import numpy as np
from research import grade_stream_shared_brush as score
from research import emit_stream_brush_path as observed
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows

RESULT = observed.PUB / "result.json"
RAW = observed.ROOT / "visits.jsonl.gz"
PRIOR = "400f1543b141a609988bc0001d5d0c7b35c1e8c1814a6fc3b1890e728c6f48d1"


def main(pin):
    assert __debug__ and not RAW.exists() and not RESULT.exists()
    t = time.perf_counter()
    c = cpu()
    seal, items, pred = observed.sealed(pin)
    cal = observed.choice.verify(seal["pins"]["option"])
    key = cal["selected"]
    previous = score.audit.keyed(score.audit.CHECK, PRIOR)
    ref = score.audit.keyed(score.baseline.RESULT, previous["result"])
    assert previous["checker"] == sha(score.audit.__file__) and ref["program"] == sha(
        score.baseline.__file__
    )
    assert ref["selection"] == "faces" and ref["freeze"] == previous["freeze"]
    assert ref["seed"] == score.baseline.SEED and ref["draws"] == score.baseline.DRAWS
    ledger = list(load_rows(score.baseline.ARCHIVE, ref["ledger"]))
    assert len(ledger) == score.audit.N
    vocab = score.audit.originals()[0]
    results = []
    for i, (r, s, v, gold) in enumerate(zip(ledger, items, pred, score.audit.sources(), strict=True)):
        assert r["i"] == s["i"] == v["i"] == i and r["donor"] == s["exchange"]
        assert (r["corpus"], r["source"]) == (s["corpus"], s["source"]) == (gold[0], gold[1])
        assert (r["label"], r["writer"]) == (gold[2], gold[3]) and r["code"] == vocab.get(gold[2], -1)
        assert r["clean"] == (gold[4] == "retain" and not r["old"] and not r["drawings"])
        # This field is only an input to the earlier estimator. Its scope is
        # the one model selected by calibration and named in the result.
        a = score.baseline.matches(v, r["code"])
        b = score.baseline.matches(pred[r["donor"]], r["code"])
        r["shared"] = {**a, "exchange": b["hit"]}
        results.append(dict(i=i, source=gold[1], **r["shared"]))
    codes = np.array([x["code"] for x in ledger])
    ids = np.array([r["top"] or [-2] * 5 for r in pred])
    first = ids[:, 0] == codes
    valid = np.asarray([p["accepted"] for p in pred])
    swap = np.asarray([x["donor"] for x in ledger])
    for name, x in dict(
        hit=first,
        correct=first & valid,
        accepted=valid,
        top5=(ids == codes[:, None]).any(1),
        exchange=ids[swap, 0] == codes,
    ).items():
        assert np.array_equal(x, [r[name] for r in results])
    reports = {}
    gate = {}
    for tag in score.audit.D:
        subset = score.group([r for r in ledger if r["corpus"] == tag], tag)
        reports[tag] = subset
        for part in ("all", "clean"):
            assert subset[part]["n"] == ref["sets"][tag][part]["n"]
        n = subset["clean"]["n"]
        hit = subset["clean"]["hit"]
        for name, pair in subset["contrasts"].items():
            parent = (
                subset["clean"]["exchange"]
                if name == "exchange"
                else ref["sets"][tag]["clean"]["models"][name]["hit"]
            )
            assert hit - parent == pair["wins"] - pair["losses"]
            if name in ("faces", "dense"):
                gate[tag + "-" + name] = 1000 * (parent - hit) <= 15 * n
        print(key, tag, hit, n, flush=True)
    gate["calibration"] = cal["paths"][key]["decision"]["eligible"]
    assert time.perf_counter() - t < 3600
    write(
        RESULT,
        dict(
            freeze=pin,
            baseline=PRIOR,
            selected=key,
            code=sha(__file__),
            reducer=sha(score.__file__),
            seed=ref["seed"],
            draws=ref["draws"],
            sets=reports,
            checks=gate,
            eligible=all(gate.values()),
            file=save_rows(RAW, results),
            cost=receipt(c, t),
        ),
    )
    assert read(RESULT)["file"] == sha(RAW)
    print(gate, sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
