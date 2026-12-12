"""Recover both frozen readings and compare at matched book granularity."""

from __future__ import annotations

from collections import Counter
import sys
import time

import numpy as np
from rapidfuzz.distance import Levenshtein

from research.calibrate_stream_columns import display, metric, cpu, receipt, save_rows, checked
from research.stream_ancient_material import normalized
from research.grade_stream_columns import only_transcripts, difference, RESULT
from research.emit_stream_typebank import audit, SETUP, inputs, ROSTER, image_from, place
from research.stream_print_bank import PRIVATE, PUBLIC
from research.stream_legend import sha, write


def mismatches(y, x):
    # One minimizing alignment. Alternative optimal paths may place substitutions elsewhere.
    ops = Levenshtein.editops(y, x)
    missing = {o.src_pos for o in ops if o.tag != "insert"}
    return missing, len(ops) - len(missing)


def common(y, ctc, retrieved):
    target, first, other = map(normalized, (y, ctc, retrieved))
    before, k = mismatches(target, first)
    after, h = mismatches(target, other)
    return dict(
        reference=len(target),
        ctc_extra=k,
        index_extra=h,
        neither=len(before & after),
        rescued=len(before - after),
        spoiled=len(after - before),
        both=len(target) - len(before | after),
    )


def score(words, labels, picks):
    summaries = {}
    differences = {}
    sets = {}
    for k, items in words.items():
        grades = [metric(y, x) for y, x in zip(labels, items, strict=True)]
        summaries[k] = display(grades)
        sets[k] = grades
    for k in sets:
        if k != "index":
            differences[k] = difference(sets[k], sets["index"], picks)
    return dict(arms=summaries, tests=differences), sets


def report(data, labels):
    n = len(labels)
    assert len(data) == n and not n % 2
    words = {tag: [r[tag] for r in data] for tag in ("ctc", "index", "old")}
    names = tuple(words)
    for tag in names:
        words[tag + "_other"] = [words[tag][i ^ 1] for i in range(n)]
    picks = np.random.default_rng(20270101).integers(0, n // 2, (10000, n // 2))
    summary, sets = score(words, labels, picks)
    trim = [y.replace("\\n", "") for y in labels]
    adjusted, _ = score({k: [x.replace("\\n", "") for x in v] for k, v in words.items()}, trim, picks)
    history = Counter()
    ledger = []
    first = {}
    for i, (y, row) in enumerate(zip(labels, data, strict=True)):
        assert row["group"] == data[i ^ 1]["group"] and row["ordinal"] == i
        entries = common(y, row["ctc"], row["index"])
        assert (
            entries["ctc_extra"] + entries["neither"] + entries["rescued"]
            == sets["ctc"][i]["standard"]["edits"]
        )
        assert (
            entries["index_extra"] + entries["neither"] + entries["spoiled"]
            == sets["index"][i]["standard"]["edits"]
        )
        history.update(entries)
        gain = sets["ctc"][i]["standard"]["edits"] - sets["index"][i]["standard"]["edits"]
        ledger.append(
            dict(
                group=row["group"],
                ordinal=i,
                image=row["image"],
                sites=entries,
                metrics={k: v[i] for k, v in sets.items()},
            )
        )
        if gain:
            first.setdefault(
                "gain" if gain > 0 else "loss", dict(ordinal=i, page=row["image"], saved=gain)
            )
    trial = summary["tests"]
    ready = all(trial[k]["ci"][0] > 0 for k in ["old", "old_other", "index_other", "ctc"])
    summary.update(
        positions=dict(history), strict_gain=ready, examples=first, markup_sensitivity=adjusted
    )
    return summary, ledger


def run(pin, original):
    start = time.perf_counter()
    cg = cpu()
    outfile = PUBLIC / "result.json"
    if outfile.exists():
        raise FileExistsError("keep original assessment")
    proof, fresh, fixed = audit(pin)
    dev = checked(SETUP, proof["development"])
    matched = checked(RESULT, original)
    if matched["freeze"] != proof["columns"]:
        raise ValueError("unrelated source scores")
    data = []
    images = 0
    pixels = 0
    for row, r, (c, raw) in zip(fresh, fixed, inputs(ROSTER, "test"), strict=True):
        assert c["image"] == r["image"]
        if not row["deferred"]:
            original_stream = place(image_from(raw), r["attributes"], "test")
            assert original_stream.fingerprint == row["fingerprint"]
            images += len(original_stream)
            pixels += sum(len(cell.rgba) // 4 for cell in original_stream.cells)
        data.append(
            dict(
                image=row["image"],
                group=row["group"],
                ordinal=row["ordinal"],
                ctc=r["columns"]["text"],
                index=row["answers"][proof["mode"]]["words"],
                old=r["old"]["text"],
            )
        )
    if images != proof["cells"]:
        raise ValueError("missing crops")
    labels = [s for _, s in only_transcripts(proof["columns"])]
    summary, ledger = report(data, labels)
    for new, old in [
        ("old", "old"),
        ("ctc", "columns"),
        ("ctc_other", "columns_other"),
        ("old_other", "old_other"),
    ]:
        assert summary["arms"][new] == matched["conditions"][old]
    assert audit(pin)[0] == proof
    decision = (
        len(data) >= 64
        and matched["preservation"]["passed"]
        and images > 0
        and matched["selected"] != "camera"
        and summary["strict_gain"]
    )
    final = dict(
        projection=pin,
        matched=original,
        books=len(data) // 2,
        method=proof["mode"],
        implementation=sha(__file__),
        verified_crops=images,
        rgba_pixels=pixels,
        available=decision,
        cells_per_second=images / max(sum(r["seconds"] for r in fresh), 1.0e-9),
        dev_cer=dev["summary"][proof["mode"]]["mean_book_cer"],
        ledger=save_rows(PRIVATE / "scores.jsonl.gz", ledger),
        resources=receipt(cg, start),
        **summary,
    )
    write(outfile, final)
    print(
        sha(outfile),
        decision,
        final["arms"]["index"]["mean_book_cer"],
        summary["tests"],
        summary["positions"],
        final["resources"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
