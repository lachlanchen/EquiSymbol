"""Read only authenticated ballots and report the same paired transfer decision."""

from collections import defaultdict, Counter
from time import perf_counter
from math import fsum
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein

from radial.stream_selection_base import lexicon
from radial.stream_scalar import letters
from research import emit_stream_scalar as emission
from research import check_stream_scalar as check
from research import grade_stream_entrance as former
from research import audit_stream_entrance as recount
from research import audit_stream_reading_transfer as second
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

HERE = "research/grade_stream_scalar.py"
OUT = emission.fit.PUBLIC / "result.json"
STORE = emission.fit.LOCAL / "marks.jsonl.gz"


def visible(units, items, codec):
    by = defaultdict(Counter)
    readings = {r["address"]: letters(r["digits"]) for r in items}

    def group(label, packet, ref):
        pred = readings.get(packet, "")
        text = ref.encode()
        codes = codec.encode(ref)
        by[label].update(
            fields=1,
            characters=len(ref),
            bytes=len(text),
            tokens=len(codes),
            same=int(ref == pred),
            missing=int(not packet),
            cells=Levenshtein.distance(ref, pred),
            byte_edit=Levenshtein.distance(text, pred.encode()),
            edit=Levenshtein.distance(codes, codec.encode(pred)),
        )

    for r in units:
        k = r["task"] + "/" + r["lang"] + "/"
        group(k + "print", r["print"], r["source"])
        if r["task"] == "read":
            for v, q in zip(r["ask"], r["questions"], strict=True):
                group(k + "question", v, q)
            for method, v in r["camera"].items():
                group(k + method, v["file"], r["source"])
    return by


def decision(reports, dev):
    result = {**dev}
    for lang in ("en", "zh"):
        qa = reports["read/" + lang]["arms"]
        tr = reports["translate/" + lang]["arms"]
        result[lang + "_articles"] = qa["scalar"]["both"] + 3 >= qa["field"]["both"]
        result[lang + "_translation"] = tr["scalar"]["chrf"] >= tr["field"]["chrf"] - 0.02
        result[lang + "_source"] = qa["scalar"]["both"] > qa["scalar-swapped"]["both"]
        result[lang + "_donor"] = tr["scalar"]["chrf"] > tr["scalar-swapped"]["chrf"]
    return dict(tests=result, eligible=all(result.values()), change_default=False)


def table(rows):
    parts = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        tag = r["task"] + "/" + r["lang"]
        for k in [tag] if r["task"] == "read" else [tag, tag + "/" + r["source"]]:
            parts[k][r["arm"]][r["unit"]].append(r)
    out = {}
    for tag, groups in parts.items():
        reading = tag.startswith("read/")
        assert set(groups) == set(emission.READ if reading else emission.MATS)
        names = sorted(groups["scalar"])
        scores = {}
        panels = {}
        for m, cluster in groups.items():
            assert sorted(cluster) == names
            data = [r for i in names for r in cluster[i]]
            q = dict(n=len(data))
            for v in ["exact", "nonempty", "eos", "truncated", "valid", "missing"] + (
                ["companion", "verbatim", "literal"] if reading else []
            ):
                q[v] = sum(r[v] for r in data)
            for v in ["f1"] if reading else ["chrf", "donor"]:
                q[v] = fsum(r[v] for r in data) / len(data)
            if reading:
                assert all([r["number"] for r in cluster[i]] == [0, 1] for i in names)
                y = [int(all(r["exact"] for r in cluster[i])) for i in names]
                q.update(both=sum(y))
            else:
                assert all(len(cluster[i]) == 1 for i in names)
                y = [r["chrf"] for r in data]
            panels[m] = q
            scores[m] = np.asarray(y)
        out[tag] = (panels, scores, names)
    return out


def aggregate(values, archive, controls):
    baseline = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for c in controls:
        group = c["task"] + "/" + c["lang"]
        for label in [group] if c["task"] == "read" else [group, group + "/" + c["source"]]:
            baseline[label][c["arm"]][c["unit"]].append(c)
    results = {}
    residuals = []
    intervals = 0
    for label, (summaries, methods, names) in values.items():
        public = archive["performance"][label]
        read = label.startswith("read/")
        for m, items in baseline[label].items():
            assert sorted(items) == names
            methods[m] = np.asarray(
                [int(all(r["exact"] for r in items[i])) if read else items[i][0]["chrf"] for i in names]
            )
            summaries[m] = public["arms"][m]
        tests = [
            ("scalar", other)
            for other in ("hard", "mean", "typed", "segmented", "field", "scalar-swapped")
        ]
        if read:
            tests.extend([("scalar-both", m) for m in ("both", "hard-both", "scalar")])
            for view in ("clean", "noisy"):
                tests.extend(
                    [
                        ("scalar-" + view, m)
                        for m in (view + "-projection", view + "-camera", "hard-" + view)
                    ]
                )
        contrasts = {}
        for m, b in tests:
            y = methods[m] - methods[b]
            d = former.interval(y)
            z = recount.compare(y)
            for a, c in zip(d["ci"], z["ci"], strict=True):
                second.compare(a, c, residuals)
            z["ci"] = d["ci"]
            second.compare(z, d, residuals)
            intervals += 1
            contrasts[m + "_vs_" + b] = d
        results[label] = dict(arms=summaries, units=len(names), contrasts=contrasts)
    return results, intervals, residuals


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
    reports, total, extra = aggregate(table(grades), before, all_previous)
    d = decision(reports, read(emission.dev.OUT)["decision"])
    h = save_rows(STORE, grades)
    write(
        OUT,
        dict(
            native=pin,
            confirmation=receipt_pin,
            old=emission.SCORES,
            bindings={u: sha(u) for u in [HERE, recount.HERE, former.HERE]},
            independent=sha(second.__file__),
            performance=reports,
            physical=visual,
            decision=d,
            intervals=total,
            maximum_error=max(diff + extra),
            grades=h,
            cost=receipt(root, start),
        ),
    )
    print(sha(OUT), d, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
