"""Exhaust all physical leaf names and check root and conditional laws."""

from __future__ import annotations

import hashlib
import math
import resource
import struct
import time
import numpy as np

from radial.stream_actions import Spellings, Alphabet
from radial.stream_codec import END, StreamCodec
from radial.stream_folio import Folio, Glyph
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_visible_law import Index, Impression
from research.stream_legend import EVIDENCE, ASSETS, sha, write

FOLDER = EVIDENCE / "visible-law"
REPORT = FOLDER / "index.json"
PLAN = "fd53b7abab69d4d0f1df4fe8b28876413d8b81d6f4259a2f8ebbfe731012d841"
THEORY = EVIDENCE / "theory/visible.json"
INK = ASSETS / "tiles/manifest.json"
PATHS = [
    INK,
    ASSETS / "bytes.json",
    FOLDER / "plan.md",
    THEORY,
    "research/formal/VisibleLaw.lean",
    "evidence/multimodal/assets.json",
    "research/check_stream_visible_law.py",
    "tests/test_stream_visible_law.py",
] + [
    "radial/stream_" + s + ".py"
    for s in ("folio", "actions", "visible_law", "tape", "factor_code", "raster", "codec")
]


def exhaust(alphabet, stops):
    start = time.perf_counter()
    joint = Joint(alphabet)
    index = Index(joint, stops)
    built = time.perf_counter() - start
    bare = index.book()
    digest = hashlib.sha256()
    seen = set()
    n = 0
    longest = 0
    first = {}
    for j, off in enumerate(index.offset):
        k = off
        cells = []
        while True:
            event = bare.edge(int(index.path[k]))
            k += 1
            if event.boundary is not None:
                break
            assert event.cell.text is None and event.cell.suggested is None
            cells.append(event.cell)
        assert k == (index.offset[j + 1] if j + 1 < index.count else len(index.path))
        expected = j if j < joint.static else index.stops[j - joint.static]
        actual = Impression(Folio(tuple(cells)), event.boundary, ())
        if cells:
            assert tuple(c.rgba for c in cells) == tuple(c.rgba for c in alphabet.action(j).cells)
            first[cells[0].digest] = first.get(cells[0].digest, 0) + 1
        assert bare.receive(actual) == expected
        key = bytes.fromhex(actual.surface.fingerprint) + event.boundary.encode()
        assert key not in seen
        seen.add(key)
        n += len(cells)
        longest = max(longest, len(cells))
        digest.update(struct.pack("<II", expected, len(key)) + key)
        if (j + 1) % 32768 == 0:
            print("checked", j + 1)
    traversal = time.perf_counter() - start - built
    del seen
    # Include a literal spelling in the bank, and a featureless
    # photograph whose transparent pixel colours remain significant.
    bank = Folio((alphabet.action(0).cells[0], Glyph(6, 1, bytes(range(24)))))
    b = index.book(bank)
    rng = np.random.default_rng(842016)
    order = list(range(joint.static)) + list(index.stops)
    labels = np.asarray(order + [joint.start, joint.start + 1])
    timing = []
    deviation = 0.0
    root_error = 0.0
    differences = 0
    draws = 256
    for i in range(draws):
        z = rng.normal(size=len(order)) * ((i % 8) + 1.0)
        gate = float(rng.uniform(-7, 3))
        v = rng.normal(size=3)
        probs = np.exp(z)
        prob = 1 / (1 + np.exp(-gate))
        probs = probs / probs.sum() * (1 - prob)
        p = prob * np.exp(v) / np.exp(v).sum()
        target = np.r_[probs, p[0] + p[2], p[1]]
        raw = np.full(index.stops[-1] + 1, -np.inf)
        raw[order] = z
        start = time.perf_counter()
        law = b.law(raw, gate, v, [0, 1, 0])
        best = b.walk(law)
        k = b.receive(best)
        timing.append(time.perf_counter() - start)
        assert k == labels[target.argmax()]
        other = b.walk(law, "mass")
        k2 = b.receive(other)
        differences += int(k != k2)
        for r, w in ((best, k), (other, k2)):
            j = int(np.flatnonzero(labels == w)[0])
            deviation = max(deviation, abs(r.logp - math.log(target[j])))
            # Slow check of every conditional on the selected path.
            a = np.arange(len(target))
            for h, step in enumerate(r.steps):
                if h == 0:
                    t = b.roots
                else:
                    t = np.ones(len(a), dtype=int)
                    lexical = a < index.count
                    t[lexical] = index.path[index.offset[a[lexical]] + h]
                chosen = t[(a == j)][0]
                mass = target[a].sum()
                a = a[t == chosen]
                root_error = max(root_error, abs(step.logp - math.log(target[a].sum() / mass)))
            assert list(a) == [j]
    assert deviation < 1e-10 and root_error < 1e-10
    return dict(
        content=joint.static,
        stop=list(index.stops),
        leaves=index.count,
        marks=n,
        unique_marks=len(index.table),
        longest=longest,
        distinct_printable_prefixes_1=len(first),
        shared_first=sum(k > 1 for k in first.values()),
        max_sharing=max(first.values()),
        vocabulary=joint.vocab,
        verified_sha256=digest.hexdigest(),
        payload_bytes=index.payload,
        construction_s=built,
        exhaustive_s=traversal,
        fixture=dict(
            distributions=draws,
            complete_match=draws,
            local_differs=differences,
            log_leaf_error=deviation,
            log_edge_error=root_error,
            law_walk_receive_median_s=float(np.median(timing)),
        ),
    )


def run():
    if REPORT.exists() or sha(FOLDER / "plan.md") != PLAN:
        raise ValueError("Use a new plan for another check")
    start = time.perf_counter()
    files = {str(p): sha(p) for p in PATHS}
    spelling = Spellings(Tiles.load(expected=files[str(INK)]))
    first = exhaust(Alphabet.native(spelling, StreamCodec.load(ASSETS / "bytes.json")), (END,))
    print(first)
    second = exhaust(Alphabet.qwen(spelling), (151643, 151645))
    print(second)
    assert files == {str(p): sha(p) for p in PATHS}
    write(
        REPORT,
        dict(
            bindings=files,
            native=first,
            partner=second,
            seconds=time.perf_counter() - start,
            maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    run()
