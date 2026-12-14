"""Reconstruct all crop-only inputs and compare observations with the old ledger."""

from collections import Counter
from hashlib import sha256
from itertools import zip_longest
from statistics import median
import json
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_exchange import loads
from radial.stream_selection_base import lexicon
from research import clock_stream_image_input as clock, emit_stream_open_print as original
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

BASE = original.src.PUB / "crop-only"
SOURCE = BASE / "protocol.md"
RESULT = BASE / "result.json"
DATA = BASE / "checks.jsonl.gz"
METHOD = "80392bf4868c648669e935e0e4ab63792c16048ecc3c11ed763664c683371ca3"
ORIGINAL = "37d22d032305b9718f12c43d95f5e96a3c1ea62c51595227b7327d70a561f184"
MODES = ("original", "compact", "line")
ARMS = ("scalar", "detect")
BOUND = (
    "radial/stream_image_input.py",
    "research/clock_stream_image_input.py",
    "research/replay_stream_image_input.py",
)


def bindings(pin):
    if not __debug__ or not pin or pin != METHOD or sha(SOURCE) != pin or sha(original.OUT) != ORIGINAL:
        raise ValueError("Authenticate the measurement and the parent outputs")
    return dict(protocol=pin, original=ORIGINAL, files={k: sha(k) for k in BOUND})


def rect(box):
    return None if box is None else list(box)


def verify(archive, joint, row, scan, mode):
    assert scan.turns == row["turns"] and scan.skew == row["skew"] and list(scan.size) == row["plane"]
    assert [rect(b) for b in scan.bounds] == row["bounds"]
    assert [dict(box=rect(b), line=y, method=m) for b, y, m in scan.cuts] == row["cuts"]
    cache = {}

    def saved(key):
        if key not in cache:
            m = row["archive"][key]
            tape = archive.read(m["stream"])
            assert sha256(tape).hexdigest() == m["stream"]
            page = joint.read(loads(tape, joint)).cells.strip_labels()
            assert key == page.fingerprint and len(page) == m["size"]
            cache[key] = page
        return cache[key]

    assert scan.raw == saved(row["original"])
    result = {}
    for arm in ARMS:
        view = scan.view(regions=arm == "detect")
        old = row["projection"][arm]
        reference = saved(old["visual"])
        mark = {m["position"]: m for m in old["marks"] if m["inserted"]}
        origins = old["origins"]
        locs = [mark[j]["box"] if i is None else row["bounds"][i] for j, i in enumerate(origins)]
        actual = [rect(b) for b in view.boxes]
        original = [
            (i, b, g)
            for i, b, g in zip(origins, locs, reference.cells, strict=True)
            if i is None or row["cuts"][i]["method"] != "layout"
        ]
        seen = [
            (i, b, g)
            for i, b, g in zip(view.origins, actual, view.visual.cells, strict=True)
            if i is None or row["cuts"][i]["method"] != "layout"
        ]
        assert original == seen
        encoded = sheet(view.visual)
        assert unpack(encoded) == view.visual
        exact = list(view.origins) == origins and locs == actual and reference == view.visual
        if exact:
            assert sha256(encoded).hexdigest() == row["archive"][old["visual"]]["visual"]
        if mode == "compact":
            assert exact
        difference = set(view.origins) ^ set(origins)
        assert exact == (not difference)
        assert all(i is not None and row["cuts"][i]["method"] == "layout" for i in difference)
        result[arm] = dict(
            exact=exact,
            altered_breaks=len(difference),
            cells=len(view.visual),
            initial=len(reference),
            insertions=len(mark),
            observed=len(seen) - len(mark),
            visual=view.visual.fingerprint,
            html=sha256(encoded).hexdigest(),
        )
    return result


def fresh(blob, key):
    records = {}
    for name in MODES:
        start = perf_counter()
        p = subprocess.run(
            [sys.executable, "-m", "research.clock_stream_image_input", name, key],
            input=blob,
            stdout=subprocess.PIPE,
            check=True,
            timeout=120,
        )
        elapsed = perf_counter() - start
        x = json.loads(p.stdout)
        assert x["key"] == key and x["mode"] == name
        records[name] = dict(elapsed=elapsed, **x)
    return records


def warm(readers, examples, checks):
    times = {k: [] for k in MODES}
    for n in range(5):
        for k in MODES[:: 1 if n % 2 == 0 else -1]:
            begin = perf_counter()
            surfaces = [clock.both(readers[k], b, k) for _, b, _ in examples]
            times[k].append(perf_counter() - begin)
            for (i, _, row), pair in zip(examples, surfaces, strict=True):
                expected = [
                    (row["projection"][arm] if k == "original" else checks[i]["outputs"][k][arm])[
                        "visual"
                    ]
                    for arm in ARMS
                ]
                assert [s.fingerprint for s in pair] == expected
            del surfaces
        print("pass", n + 1, {k: round(v[-1], 3) for k, v in times.items()}, flush=True)
    return {k: dict(seconds=v, range=[min(v), max(v)], median=median(v)) for k, v in times.items()}


def totals(records):
    summary = {}
    for k in MODES[1:]:
        summary[k] = {}
        for arm in ARMS:
            tally = Counter()
            for item in records:
                v = item["outputs"][k][arm]
                tally.update({field: int(x) for field, x in v.items() if isinstance(x, int)})
            summary[k][arm] = dict(pages=len(records), **tally)
    return summary


def eligibility(counts, timing, baseline):
    choices = []
    for k in MODES[1:]:
        if (
            all(c["pages"] == c["exact"] for c in counts[k].values())
            and timing[k]["median"] <= timing["original"]["median"]
        ):
            choices.append(k)
    return min(choices, key=lambda k: baseline[k]["model_bytes"], default="original")


def main(pin):
    t = perf_counter()
    cg = cpu()
    inputs = bindings(pin)
    if RESULT.exists() or DATA.exists():
        raise ValueError("Retain previous measurements")
    old = original.src
    refs = load_rows(old.REFERENCE, read(old.ROSTER)["reference"])
    active = {}
    category = Counter()
    examples = []
    checks = []
    with ZipFile(original.PICTURES) as z:
        for i, (entry, prior) in enumerate(zip_longest(original.rows(ORIGINAL), refs)):
            row, b = entry
            assert row["key"] == prior["key"] == sha256(b).hexdigest()
            assert row["id"] == prior["id"] == i
            if i == 0:
                cold = fresh(b, row["key"])
                active = {k: clock.restore(k) for k in MODES}
                _, joint = lexicon()
                assert [row["projection"][a]["visual"] for a in ARMS] == cold["original"]["fingerprints"]
            kind = prior["kind"]
            if category[kind] < 4:
                examples.append((i, b, row))
            category[kind] += 1
            outputs = {}
            for k in MODES[1:]:
                outputs[k] = verify(z, joint, row, active[k].observe(b), k)
                if i == 0:
                    assert [outputs[k][a]["visual"] for a in ARMS] == cold[k]["fingerprints"]
            checks.append(
                dict(index=i, source=row["key"], kind=kind, raw=row["original"], outputs=outputs)
            )
            if (i + 1) % 20 == 0:
                print(i + 1, round(perf_counter() - t, 2), flush=True)
    assert len(checks) == 490
    counts = totals(checks)
    timing = warm(active, examples, checks)
    choice = eligibility(counts, timing, cold)
    assert bindings(pin) == inputs
    assert all(sha(f) == meta["sha256"] for item in cold.values() for f, meta in item["files"].items())
    cost = receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 3600
    ledger = save_rows(DATA, checks)
    write(
        RESULT,
        dict(
            bindings=inputs,
            categories=category,
            cold=cold,
            warm=timing,
            indices=[i for i, _, _ in examples],
            counts=counts,
            choice=choice,
            ledger=ledger,
            cost=cost,
        ),
    )
    print(choice, sha(RESULT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
