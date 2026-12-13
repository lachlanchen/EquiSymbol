"""Reopen physical strips, divide them by the recorded boundaries and read every action."""

from __future__ import annotations

from collections import defaultdict, Counter
import math
import sys
import time

import numpy as np

from radial.stream_exchange import loads
from radial.stream_folio import Folio
from radial.stream_codec import END
from radial.stream_partner import STOPS
from research import emit_stream_visible as run
from research import audit_stream_dialogue as independent
from research import grade_stream_dialogue as grade
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, write


def inspect(root, row, model, bank, index):
    counts = Counter()
    if row["policy"] == "ordinary":
        assert not row["trace"] and not row["files"]["visible"]
        return counts
    stops = (END,) if model == "native" else tuple(sorted(STOPS))
    photos = {grade.picture(g): i for i, g in enumerate(bank.cells)}
    assert len(photos) == len(bank)
    pages = [(root / z["path"]).read_bytes() for z in row["files"]["visible"]]
    flat = Folio.join(pages)
    start = 0
    edits = 0
    for j, (a, t) in enumerate(zip(row["actions"], row["trace"], strict=True)):
        k = start + t["marks"]
        piece = Folio(flat.cells[start:k])
        assert piece.fingerprint == t["visual"] and len(piece) == t["marks"]
        steps = t["branches"]
        assert [x["label"] for x in steps] == [*[c.digest for c in piece.cells], t["end"]]
        assert abs(math.fsum(x["logp"] for x in steps) - t["logp"]) < 1e-10
        for u, x in enumerate(steps):
            assert x["choices"] >= 1 and x["logp"] <= x["mass_logp"] + 1e-10 and x["mass_logp"] < 1e-10
            if x["edited"]:
                assert row["policy"] == "edit" and j == 0
                edits += 1
            else:
                assert x["label"] == x["mass_winner" if row["policy"] == "mass" else "best_path"]
            counts["events"] += 1
            counts["forks"] += x["choices"] > 1
            counts["different"] += x["mass_winner"] != x["best_path"]
            counts["root_diff"] += u == 0 and x["mass_winner"] != x["best_path"]
        if t["end"] == "picture":
            assert len(piece) == 1
            action = index.start + photos[grade.picture(piece.cells[0])]
            counts["drawings"] += 1
        elif t["end"] == "word":
            action = index.alphabet.address(piece)
            assert piece.fingerprint == index.alphabet.action(action).fingerprint
            counts["spellings"] += 1
        else:
            assert not piece and j == len(row["actions"]) - 1
            action = stops[("stop", "close").index(t["end"])]
            counts["end"] += 1
        assert a == action
        counts["actions"] += 1
        counts["marks"] += len(piece)
        start = k
    assert start == len(flat)
    assert edits == (2 if row["policy"] == "edit" else 0)
    if edits:
        assert row["copies"][0] == len(bank) - 1 and flat.cells[0].rgba == bank.cells[-1].rgba
    return counts


def compare(mode, ledger, roster, questions, keys, backings, first, other):
    _, place = run.files(mode)
    source_index = first if mode == "native" else other
    items = defaultdict(list)
    counts = defaultdict(Counter)
    rows = []
    for raw in ledger:
        i = raw["i"]
        case = roster[3 * i]
        q = questions[i]
        k = i // 4
        assert case["article"] == raw["article"] and q["sha"] == raw["question"]
        assert case["layout"] == "intact" and case["example"] == i
        bank = loads((run.INPUTS / raw["article"]).read_bytes(), first).bank
        method = raw["policy"]
        counts[method].update(inspect(place, raw, mode, bank, source_index))
        result = grade.material(mode, raw, bank, first, other)
        assert (
            result["packet"] == raw["files"]["sha"]
            and result["addresses"] == raw["copies"]
            and result["pixels"] == raw["visual"]
        )
        unrolled = independent.reconstruct(raw, mode, source_index, bank.cells)
        assert all(unrolled[name] == result[name] for name in unrolled)
        if method == "edit":
            assert i == 0 and result["images"][0] == bank.cells[-1].digest
            continue
        a = grade.score(mode, "intact", q, keys[k], result, None)
        b = independent.grade(
            dict(arm=mode, layout="intact", reverse=q["reverse"]),
            unrolled,
            keys[k][0],
            None,
            backings[k],
        )
        assert a == b
        items[method].append((raw, a))
        rows.append(dict(i=i, arm=mode, policy=method, grade=a))
    totals = {}
    for method in run.POLICIES:
        data = items[method]
        assert [r["i"] for r, _ in data] == list(range(32))
        timing = [r["wall"] for r, _ in data]
        tests = {}
        for field in ("actions", "visual", "stop", "copies"):
            tests[field] = sum(
                prev[field] == new[field]
                for (prev, _), (new, _) in zip(items["ordinary"], data, strict=True)
            )
        hit = {key: sum(d[key] for _, d in data) for key in data[0][1]}
        changes = {
            key: run.previous.tally([a[key] for _, a in items["ordinary"]], [x[key] for _, x in data])
            for key in ("main", "grounded", "pictures", "language", "ended")
        }
        totals[method] = dict(
            n=len(data),
            same=tests,
            hits=hit,
            paired=changes,
            figures=sum(len(r["copies"]) for r, _ in data),
            decisions=sum(len(r["actions"]) for r, _ in data),
            readback=counts[method],
            seconds=sum(timing),
            median=float(np.median(timing)),
            p90=float(np.quantile(timing, 0.9)),
        )
    assert counts["path"]["drawings"] == totals["path"]["figures"]
    assert counts["mass"]["drawings"] == totals["mass"]["figures"]
    edit = next(r for r in ledger if r["policy"] == "edit")
    old = items["ordinary"][0][0]
    return dict(
        trials=totals,
        exact_parity=all(n == 32 for n in totals["path"]["same"].values()),
        conditioned=dict(
            drawings=counts["edit"]["drawings"],
            steps=len(edit["actions"]),
            stop=edit["stop"],
            changed=old["actions"] != edit["actions"],
            tail_changed=old["actions"][1:] != edit["actions"][1:],
            first_pixels_exact=True,
        ),
    ), rows


def main(stability, *pins):
    start = time.perf_counter()
    cg = grade.sheets.cpu()
    if run.RESULT.exists():
        raise FileExistsError(run.RESULT)
    questions, roster, weights = run.confirm(stability)
    data = {}
    for m, pin in zip(run.ARMS, pins, strict=True):
        info, data[m] = run.closed(m, pin, stability)
        assert info["fit"] == (run.previous.driver.lookup.CHOICE if m == "native" else weights[m])
    keys = grade.sources()
    backings = independent.catalog([k[0] for k in keys])
    native, other = run.previous.driver.compare.lexicons()
    results = {}
    rows = []
    for m in run.ARMS:
        results[m], r = compare(m, data[m], roster, questions, keys, backings, native, other)
        rows.extend(r)
    private = save_rows(run.PRIVATE / "grades.jsonl.gz", rows)
    write(
        run.RESULT,
        dict(
            bindings=run.pins(),
            earlier=stability,
            arms=dict(zip(run.ARMS, pins)),
            units="eight repeated illustrated families in two languages and two orders",
            ledger=private,
            results=results,
            cost=grade.sheets.receipt(cg, start),
        ),
    )
    print("verified", sha(run.RESULT), [(k, v["exact_parity"]) for k, v in results.items()])


if __name__ == "__main__":
    main(*sys.argv[1:])
