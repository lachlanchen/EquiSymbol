"""Photograph-to-paired-view replay at original crop resolution. No text supervision."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import struct
import sys
import time
from zipfile import ZipFile
import numpy as np
from PIL import Image

from radial.ilm.paper import scan_image, KERNEL, COEFFICIENTS
from radial.ilm.correspondence import ends, groups
from research.column_phase_sources import check, sha, unpack, pack, write, ARCHIVE
from research.emit_column_phase import L, PRIVATE, page_rgba, verify, FROZEN
from research.assess_column_phase import check_seal
from research.stream_legend import EVIDENCE

HOME = EVIDENCE / "ilm" / "book"
PUBLIC = HOME / "pages.jsonl.gz"
RESULT = HOME / "result.json"
SEED = 20261228
DRAWS = 10_000
MODES = ("aligned", "exact", "index", "equal")


def binding(source, plan):
    check(sha(FROZEN) == source and sha(HOME / "protocol.md") == plan, "wrong reservation")
    check_seal(source)
    files = (
        HOME / "protocol.md",
        FROZEN,
        Path(__file__).relative_to(Path.cwd()),
        "radial/offline/frame.js",
        "radial/offline/camera.js",
        "radial/offline/columns.js",
        "radial/ilm/paper.py",
        "radial/ilm/correspondence.py",
        "radial/ilm/recut.py",
        "research/assess_column_phase.py",
        "research/emit_column_phase.py",
        "research/column_phase_sources.py",
        "tests/test_check_ilm_paper.py",
        "tests/test_ilm_correspondence.py",
        "tests/test_ilm_paper.py",
        HOME / "theory.json",
    )
    return {str(k): sha(k) for k in files}


def crop_hash(layout, side):
    tape = layout.stream(("phase", "rate")[side])
    h = sha256()
    size = 0
    boxes = [box for r in layout.bands for box in r[side]]
    for i, (g, box) in enumerate(zip(tape.cells, boxes, strict=True)):
        h.update(struct.pack("<IIII", *box))
        h.update(g.rgba)
        size += len(g.rgba)
    return dict(n=len(boxes), bytes=size, sha256=h.hexdigest(), stream=tape.fingerprint)


def references(rows):
    box = np.asarray([v for r in rows for v in r["boxes"]], dtype=np.float64).reshape(-1, 4)
    check(np.isfinite(box).all() and len(box) > 0, "bad references")
    return (box[:, :2] + box[:, 2:]) * 0.5


def hit_sets(centres, cells):
    if not cells:
        return []
    x, y = centres.T
    boxes = np.asarray(cells).reshape(-1, 4)
    hits = []
    for i in range(0, len(boxes), 32):
        a, b, c, d = np.split(boxes[i : i + 32], 4, axis=1)
        inside = (a <= x) & (x < c) & (b <= y) & (y < d)
        hits.extend(set(k.nonzero()[0].tolist()) for k in inside)
    return hits


def correspond(mode, left, right, vertical):
    if mode in ("aligned", "exact"):
        return ends(left, right, vertical, exact=mode == "exact")
    if mode == "equal" and len(left) != len(right):
        return ()
    if mode not in ("index", "equal"):
        raise ValueError("unknown control")
    return tuple((i, i) for i in range(1, min(len(left), len(right)) + 1))


def compare(centres, bands, vertical):
    res = {}
    C = len(centres)
    measure = [(hit_sets(centres, left), hit_sets(centres, right)) for left, right in bands]
    for mode in MODES:
        counts = Counter()
        covered = set()
        for (left, right), (a, b) in zip(bands, measure, strict=True):
            pair = correspond(mode, left, right, vertical)
            counts["rejected" if not pair else "accepted"] += 1
            for (i, u), (j, v) in groups(pair):
                counts["groups"] += 1
                counts["phase"] += u - i
                counts["rate"] += v - j
                counts["unequal"] += int(u - i != v - j)
                first = set().union(*a[i:u])
                other = set().union(*b[j:v])
                if first != other:
                    counts["conflict"] += 1
                elif not first:
                    counts["empty"] += 1
                else:
                    counts["one" if len(first) == 1 else "several"] += 1
                    covered.update(first)
        item = {
            k: counts[k]
            for k in (
                "accepted",
                "rejected",
                "groups",
                "phase",
                "rate",
                "unequal",
                "empty",
                "one",
                "several",
                "conflict",
            )
        }
        item.update(covered=len(covered), coverage=len(covered) / C)
        check(
            item["empty"] + item["one"] + item["several"] + item["conflict"] == item["groups"],
            "group totals",
        )
        res[mode] = item
    return res


def one(meta, gold, entry, rgba):
    check(all(meta[k] == entry[k] for k in ("source", "book", "part", "key")), "page order")
    check(
        gold["pixels"] == meta["pixels"] and [r["rect"] for r in gold["rows"]] == meta["lines"],
        "reference page",
    )
    out = entry["complete"]
    verify(out["trace"], out["pred"], rgba)
    raw = sha256(rgba.tobytes()).hexdigest()
    check(out["input"] == raw, "source hash")
    start = time.perf_counter()
    layout = scan_image(Image.fromarray(rgba))
    elapsed = time.perf_counter() - start
    check(layout.vertical == out["plan"]["v"] and layout.pixels == raw, "orientation")
    proposals = tuple(
        (tuple(map(tuple, r["phase"]["boxes"])), tuple(map(tuple, r["rate"]["boxes"])))
        for r in out["pred"]
    )
    check(layout.bands == proposals, "re-measured cuts")
    expected = []
    for name in ("phase", "rate"):
        measure = crop_hash(layout, len(expected))
        trace = {k: measure[k] for k in ("n", "bytes", "sha256")}
        verify(trace, [{"phase": r[name]} for r in out["pred"]], rgba)
        if name == "phase":
            check(trace == out["trace"], "phase bytes")
        expected.append(measure)
    cuts = time.perf_counter()
    batch = [(len(a), len(b), len(end)) for a, b, end in layout.paired()]
    paired = time.perf_counter() - cuts
    ref = references(gold["rows"])
    scores = compare(ref, layout.bands, layout.vertical)
    main = scores["aligned"]
    check(
        [sum(t[i] for t in batch) for i in range(3)] == [main[k] for k in ("phase", "rate", "groups")],
        "training replay",
    )
    return dict(
        book=meta["book"],
        part=meta["part"],
        leaf=meta["leaf"],
        effect=meta.get("effect", "original"),
        source=meta["source"],
        pixels=raw,
        vertical=layout.vertical,
        rows=len(layout.bands),
        targets=len(ref),
        measurements=expected,
        chunks=len(batch),
        scores=scores,
        cost=dict(scan_seconds=elapsed, pair_seconds=paired),
    )


def interval(d, weights):
    delta = d @ weights.T
    low, high = np.quantile(delta, (0.025, 0.975))
    return dict(difference=float(d.mean()), lower=float(low), upper=float(high))


def pool(data):
    seats, owner = np.unique([str(r["leaf"]) for r in data], return_inverse=True)
    N = len(seats)
    draws = np.random.default_rng(SEED).integers(N, size=(DRAWS, N))
    freq = np.zeros((DRAWS, N))
    np.add.at(freq, (np.arange(DRAWS)[:, None], draws), 1)
    w = freq[:, owner]
    w /= w.sum(axis=1, keepdims=True)
    density = {k: np.array([r["scores"][k]["coverage"] for r in data]) for k in MODES}
    table = {}
    for k in MODES:
        tally = Counter()
        for rec in data:
            tally.update({s: v for s, v in rec["scores"][k].items() if s != "coverage"})
        total = tally["groups"] - tally["empty"]
        table[k] = dict(
            tally,
            coverage=float(density[k].mean()),
            disagreement=tally["conflict"] / total if total else None,
        )
    margin = {m: interval(density["aligned"] - density[m], w) for m in MODES[1:]}
    decision = (
        margin["equal"]["lower"] > 0
        and table["aligned"]["disagreement"] is not None
        and table["index"]["disagreement"] is not None
        and table["aligned"]["disagreement"] <= table["index"]["disagreement"]
    )
    return dict(
        pages=len(data),
        leaves=N,
        targets=sum(r["targets"] for r in data),
        bands=sum(r["rows"] for r in data),
        phase=sum(r["measurements"][0]["n"] for r in data),
        rate=sum(r["measurements"][1]["n"] for r in data),
        rows=sum(r["chunks"] for r in data),
        methods=table,
        paired=margin,
        qualifies=decision,
    )


def resources():
    name = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1][1:]
    return {
        k: int((name / ("memory." + k)).read_text()) for k in ("peak", "swap.peak", "max", "swap.max")
    }


def main(source, plan):
    start = time.perf_counter()
    check(not RESULT.exists() and not PUBLIC.exists(), "already measured")
    current = resources()
    check(current["max"] <= 5 * 1024**3 and current["swap.max"] == 0, "memory caps")
    pinned = binding(source, plan)
    records = []
    by = defaultdict(list)
    with ZipFile(ARCHIVE) as z:
        for i, (m, g, o) in enumerate(
            zip(
                unpack(L / "sources.jsonl.gz"),
                unpack(L / "targets.jsonl.gz"),
                unpack(PRIVATE),
                strict=True,
            )
        ):
            row = one(m, g, o, page_rgba(m, z))
            records.append(row)
            by[row["book"] + "/" + row["part"]].append(row)
            if (i + 1) % 20 == 0:
                print(i + 1, row["book"], round(time.perf_counter() - start, 2), flush=True)
    table = {k: pool(v) for k, v in sorted(by.items())}
    check(len(records) == 287 and len([v for v in table if v.endswith("/test")]) == 4, "roster")
    decision = all(row["qualifies"] for k, row in table.items() if k.endswith("/test"))
    check(pinned == binding(source, plan), "binding changed")
    pack(PUBLIC, records)
    cost = dict(cpu=time.process_time(), wall=time.perf_counter() - start, **resources())
    check(cost["wall"] < 5400 and not cost["swap.peak"], "cost cap")
    doc = dict(
        binds=pinned,
        pages=len(records),
        ledger=sha(PUBLIC),
        kernel=KERNEL,
        filter=COEFFICIENTS,
        seed=SEED,
        draws=DRAWS,
        groups=table,
        passes=decision,
        cost=cost,
    )
    write(RESULT, doc)
    print(sha(RESULT), decision, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
