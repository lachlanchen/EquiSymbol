"""Read only authenticated ballots and report the same paired transfer decision."""

from collections import defaultdict
from time import perf_counter
from math import fsum
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein

from radial.stream_selection_base import lexicon
from radial.stream_scalar import letters
from research import emit_stream_scalar_cuts as emission
from research import check_stream_scalar_cuts as check
from research import grade_stream_scalar as parent
from research.grade_stream_scalar import aggregate, visible, decision, table
from research import grade_stream_crop_readings as crop
from research import grade_stream_entrance as former
from research import audit_stream_entrance as recount
from research import audit_stream_reading_transfer as second
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

HERE = "research/grade_stream_scalar_cuts.py"
OUT = emission.fit.PUBLIC / "result.json"
STORE = emission.fit.LOCAL / "marks.jsonl.gz"


PARENT = "48cb0c1d01aa29c3593fe30d263aa515fd16f87973dcfb970c57bcbd110f39d2"
CROPS = "ef3c7ed310ffbda6e3945dca460b2916104c0c7cba75adc2610eea6a4154cb99"
CHECKED = "7ba0ef5ef42d4352d7c090b69348149371024088da72670480d01dc2fabe7dd3"


def matched(groups, units, items, codec, reports, visual):
    """Pair only identical tasks and article IDs. Smaller edit rate is better."""
    assert sha(parent.OUT) == PARENT and sha(crop.OUT) == CROPS
    assert sha(crop.out.m.PUBLIC / "verification.json") == CHECKED
    baseline = read(parent.OUT)
    pages = read(crop.OUT)
    cfile = "answers.jsonl.gz"
    general = list(load_rows(parent.STORE, baseline["grades"]))
    previous = table(general)
    control = list(load_rows(crop.ROOT / cfile, pages["files"][cfile]))
    index = {(r["id"], r["number"], r["arm"]): r for r in control}
    assert len(index) == len(control)
    for r in general:
        if r["arm"] not in ("scalar-clean", "scalar-noisy"):
            continue
        z = index[r["id"], r["number"], r["arm"].split("-")[1] + "-cuts"]
        assert (z["unit"], z["lang"]) == (r["unit"], r["lang"])
    initial = emission.control
    assert sha(initial.FROZEN) == emission.RELEASE_CONTROL
    k = "readings.jsonl.gz"
    olds = list(load_rows(initial.RELEASE / k, read(initial.FROZEN)["files"][k]))
    assert visible(units, olds, codec) == baseline["physical"]
    assert {r["address"]: r["source"] for r in olds} == {r["address"]: r["source"] for r in items}
    checks = {}
    shifts = {}
    res = []

    def interval(d):
        p = former.interval(d)
        q = recount.compare(d)
        for x, y in zip(p["ci"], q["ci"], strict=True):
            second.compare(x, y, res)
        q["ci"] = p["ci"]
        second.compare(p, q, res)
        return p

    for k, (_, values, ids) in groups.items():
        old, orig, order = previous[k]
        assert order == ids
        changes = {}
        for method, seq in orig.items():
            assert old[method] == baseline["performance"][k]["arms"][method]
            changes[method] = interval(values[method] - seq)
        if k.startswith("read/"):
            lang = k.split("/")[-1]
            for edition in ("clean", "noisy"):
                name = "scalar-" + edition
                cells = k + "/" + edition
                query = pages["questions"][edition + "_" + lang]["scores"]["cuts"]
                lookup = {
                    (r["unit"], r["number"]): r["exact"]
                    for r in control
                    if r["arm"] == edition + "-cuts" and r["lang"] == lang
                }
                assert len(lookup) == len(ids) * 2 == query["n"]
                comp = np.array([int(lookup[i, 0] and lookup[i, 1]) for i in ids])
                assert comp.sum() == query["both"] and sum(lookup.values()) == query["exact"]
                checks[lang + "_" + edition + "_articles"] = (
                    reports[k]["arms"][name]["both"] + 3 >= query["both"]
                )
                checks[lang + "_" + edition + "_cells"] = (
                    visual[cells]["cells"] < baseline["physical"][cells]["cells"]
                )
                changes[name + "_vs_cuts"] = interval(values[name] - comp)
        shifts[k] = changes
    rates = {}

    def edits(rows):
        return {r["address"]: letters(r["digits"]) for r in rows}

    a = edits(items)
    b = edits(olds)
    by = defaultdict(list)
    for row in sorted(units, key=lambda x: (x["task"], x["lang"], x["unit"])):
        key = row["task"] + "/" + row["lang"] + "/"

        def rate(addr, text):
            return (
                Levenshtein.distance(b.get(addr, ""), text) - Levenshtein.distance(a.get(addr, ""), text)
            ) / len(text)

        by[key + "print"].append(rate(row["print"], row["source"]))
        if row["task"] == "read":
            for name, v in row["camera"].items():
                by[key + name].append(rate(v["file"], row["source"]))
            by[key + "question"].append(
                fsum(rate(x, z) for x, z in zip(row["ask"], row["questions"], strict=True)) / 2
            )
    for k, d in by.items():
        rates[k] = interval(np.asarray(d))
    return dict(shifts=shifts, saved_character_rate=rates), checks, res


def verified(pin, receipt_pin):
    if not __debug__ or sha(check.OUT) != receipt_pin:
        raise ValueError("Require original physical verification")
    x = read(check.OUT)
    assert x["freeze"] == pin and x["script"] == sha(check.HERE)
    return emission.verify(pin)


def main(pin, receipt_pin):
    start = perf_counter()
    root = cpu()
    if OUT.exists() or STORE.exists():
        raise FileExistsError("Use unscored cohort")
    m, units, cases, outputs, items = verified(pin, receipt_pin)
    before = read(former.OUT)
    assert sha(former.OUT) == emission.SCORES
    all_previous = list(load_rows(former.ANSWERS, before["grades"]))
    assert len(all_previous) == before["rows"]
    codec, _ = lexicon()
    visual = visible(units, items, codec)
    gold = former.old.reference(units)
    grades = list(former.old.scores(cases, units, outputs, gold))
    ledger = {(r["id"], r["number"], r["arm"]): r for r in grades}
    assert len(ledger) == 2232
    diff = []
    for key, header, body in recount.verify_records(
        units, [cases], [outputs], ledger, second.keyset(units)
    ):
        second.compare(header | body, ledger.pop(key), diff)
    assert not ledger
    groups = table(grades)
    reports, total, extra = aggregate(groups, before, all_previous)
    paired, tests, res = matched(groups, units, items, codec, reports, visual)
    d = decision(reports, read(emission.dev.OUT)["decision"] | tests)
    h = save_rows(STORE, grades)
    write(
        OUT,
        dict(
            native=pin,
            paired=paired,
            initial=PARENT,
            cuts=CROPS,
            cuts_check=CHECKED,
            confirmation=receipt_pin,
            old=emission.SCORES,
            bindings={u: sha(u) for u in [HERE, parent.HERE, recount.HERE, former.HERE]},
            independent=sha(second.__file__),
            performance=reports,
            physical=visual,
            decision=d,
            intervals=total,
            maximum_error=max(diff + extra + res),
            grades=h,
            cost=receipt(root, start),
        ),
    )
    print(sha(OUT), d, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
