"""Verify the character stream, then quantify shifts from the original 361 hits."""

from collections import Counter
import argparse
from statistics import median
import time

from radial.stream_folio import Glyph
from research.grade_stream_caption import SCORES
from research.read_stream_caption import (
    PREVIOUS,
    SEALED,
    DEC,
    CONFIG,
    PUBLIC,
    OUT,
    DECISIONS,
    read,
    sha,
    write,
    PRED,
    FREEZE,
    expense,
    GROUPS,
    links,
    sample,
    inputs,
    acquire,
    decide,
)

RESULT = PUBLIC / "result.json"
ARMS = ("whole", "open", "label")


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a):
        next_row = [1 + i]
        for j, y in enumerate(b):
            next_row.append(min(row[j] + int(x != y), row[j + 1] + 1, next_row[j] + 1))
        row = next_row
    return row[-1]


def check(pin):
    if not pin or sha(SEALED) != pin:
        raise ValueError("Missing external pin")
    reg = read(SEALED)
    if (
        sha(DEC) != reg["decisions"]
        or reg["bindings"] != links()
        or sha(CONFIG) != reg["config"]
        or sha(OUT / "result.json") != PREVIOUS
        or sha(FREEZE) != PRED
        or sha(DECISIONS) != read(FREEZE)["decisions"]
        or sha(SCORES) != read(OUT / "result.json")["ledger"]
    ):
        raise ValueError("Changed reading")
    threshold = read(CONFIG)["choice"]["threshold"]
    data = read(DEC)
    old = read(DECISIONS)
    assert tuple(data) == GROUPS
    for p in GROUPS:
        key = {d["id"]: d for d in inputs(p)}
        assert len(data[p]) == sum(bool(q["indices"]) for q in old[p]) > 0
        for d, q in zip(data[p], (q for q in old[p] if q["indices"]), strict=True):
            assert d["id"] == q["id"] and d["png"] == q["png"] == key[d["id"]]["png"]
            image = acquire(key[d["id"]])
            for r, c in zip(d["replies"], q["captions"], strict=True):
                assert c["label"] == r["whole"]["label"] and r["index"] == c["index"]
                assert c["confidence"] == r["whole"]["confidence"]
                assert (r["label"], r["origin"]) == decide(c["label"], r["open"], r["lower"], threshold)
                assert len(r["letters"]) == len(r["open"] or "") == len(r["lower"])
                for a, b, n in zip(r["lower"], r["upper"], r["groups"], strict=True):
                    assert 0 <= a <= b <= 1 and b - a <= 0.00500000001 and 1 <= n <= 176
                for pic in [r["strip"], *r["letters"]]:
                    if pic:
                        cell = Glyph.from_image(image.crop(pic["box"]), box=pic["box"])
                        assert sample(cell) == pic
    return data


def grade(cases, roster):
    counts = {k: Counter() for k in ARMS}
    origins = Counter()
    change = Counter()
    examples = []
    groups = []
    ms = []
    total = 0
    matched = 0
    for page, d in zip(cases, roster, strict=True):
        assert page["id"] == d["id"]
        table = {v["index"]: v for v in d["replies"]}
        ms.append(d["seconds"] * 1000)
        origins.update(v["origin"] for v in d["replies"])
        for v in d["replies"]:
            groups.extend(v["groups"])
        exact = {k: True for k in ARMS}
        for req in page["votes"]["caption"]:
            rec = table.pop(req["index"], None)
            ref = req["expected"]
            seen = req["known"]
            ans = {k: (rec[k] if rec else None) for k in ARMS}
            ans["whole"] = ans["whole"]["label"] if rec else None
            total += 1
            matched += int(rec is not None)
            assert ans["whole"] == req["predicted"]
            for arm in ARMS:
                predicted = ans[arm]
                ok = predicted == ref
                exact[arm] &= ok
                counts[arm].update(
                    total=1,
                    hit=int(ok),
                    wrong=int(bool(predicted) and not ok),
                    abstain=int(not predicted),
                    characters=len(ref),
                    edits=distance(ref, predicted or ""),
                    unseen=int(not seen),
                    unseen_hits=int(not seen and ok),
                    length=int(len(ref) == len(predicted or "")),
                )
            a, b = ans["whole"] == ref, ans["label"] == ref
            change.update(
                retained=int(a and b),
                lost=int(a and not b),
                new=int(b and not a),
                added_error=int(bool(ans["label"]) and not b and (not ans["whole"] or a)),
            )
            if not seen or (ans["whole"] and not a) or (a and not b) or (ans["label"] and not b):
                examples.append(dict(reference=ref, known=seen, **ans))
        for arm in ARMS:
            for rec in table.values():
                value = rec[arm] if arm != "whole" else rec[arm]["label"]
                if value:
                    counts[arm].update(extra=1, wrong=1, edits=len(value))
                    exact[arm] = False
            counts[arm].update(perfect=int(exact[arm]))
    report = dict(
        arms=counts,
        change=change,
        origins=origins,
        diagnostics=examples,
        pages=len(cases),
        total=total,
        matched=matched,
        ms_median=median(ms),
        positions=len(groups),
        average_groups=sum(groups) / max(len(groups), 1),
        full_groups=groups.count(176),
    )
    return report


def main(pin):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    t, c = time.perf_counter(), time.process_time()
    data = check(pin)
    before = read(SCORES)
    res = {p: grade(before[p]["cases"], data[p]) for p in GROUPS}
    kept = sum(v["change"]["retained"] for v in res.values())
    errors = sum(v["arms"]["label"]["wrong"] for v in res.values())
    assert sum(v["arms"]["whole"]["hit"] for v in res.values()) == 361
    assert sum(v["arms"]["whole"]["wrong"] for v in res.values()) == 3
    write(
        RESULT,
        dict(
            code=sha(__file__),
            freeze=pin,
            previous=PREVIOUS,
            groups=res,
            retain=kept,
            incorrect=errors,
            use_combined=errors < 3 and kept >= 360,
            cost=expense(t, c),
        ),
    )
    print(sha(RESULT), kept, errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("freeze")
    main(p.parse_args().freeze)
