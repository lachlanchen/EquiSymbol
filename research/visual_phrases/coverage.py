"""How often would compulsory whole-run output lose every approved source interval?"""

from __future__ import annotations

from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol.phrase_reader import distribute
from research.glyph_law.inputs import bounds, receipt
from research.question_change import paths as d
from . import prepare as p

OUT = p.PUBLIC / "addresses.json"


def locations(rows, sites, marks):
    # Records in the course are local to the passage. Each key points to
    # the start glyph and the number of following glyphs (0..95).
    index = np.repeat(np.arange(len(rows)), rows["count"])
    a, w = np.divmod(sites.astype("i8"), 96)
    assert np.all(a + w < rows["p"][index]) and np.all(w >= 0)
    home = (rows["start"] + rows["q"])[index]
    left = home + a
    right = left + w
    owner = marks[left] & 1023
    # Allow a word to begin with *or* just after its own boundary space.
    begin = (a == 0) | (owner != (marks[left - 1] & 1023))
    head = (marks[left] & 1024) != 0
    tail = (marks[right] & 2048) != 0
    compatible = (begin | head) & tail

    def possible(when):
        return np.logical_or.reduceat(when, rows["address"].astype("i8"))

    return (
        index,
        dict(
            exact=possible(begin & tail),
            head=possible(head & tail),
            flexible=possible(compatible),
            start=possible(begin | head),
            end=possible(tail),
        ),
        compatible,
    )


def summary(rows, index, types, compatible, pairs, *, group=None):
    use = rows["group"] == group if group is not None else np.ones(len(rows), bool)
    selected = use[index]
    candidates = pairs[use[pairs].all(1)]
    return dict(
        questions=int(use.sum()),
        intervals=int(selected.sum()),
        legal_alternatives=int(compatible[selected].sum()),
        **{k: int(flags[use].sum()) for k, flags in types.items()},
        lost=int((~types["flexible"][use]).sum()),
        pairs_in_selection=len(candidates),
        both_flexible=int(types["flexible"][candidates].all(1).sum()),
    )


def numerical(rows, marks):
    """Use the actual padded layouts with independent, seeded endpoint scores."""
    rng = np.random.Generator(np.random.PCG64(603195))
    chosen = np.hstack([np.flatnonzero(rows["group"] == i)[:32] for i in range(len(d.NAMES))])
    x = rows[chosen]
    width = 960
    t = np.arange(width)[None, :]
    length = (x["q"] + x["p"])[:, None]
    valid = t < length
    at = np.where(valid, x["start"][:, None] + t, 0)
    owners = np.where(valid, marks[at] & 1023, 0).astype("i8")
    size = int(owners.max()) + 1
    v = torch.from_numpy(valid)
    a = torch.from_numpy(owners)
    n = len(chosen)
    results = {}
    for scale in (1, 25):
        site = torch.from_numpy(rng.normal(size=(n, width, 2)).astype("f4") * scale)
        coarse = torch.from_numpy(rng.normal(size=(n, size, 2)).astype("f4") * scale)
        out = distribute(coarse, site, a, v)
        assert torch.isfinite(out[v]).all() and torch.isneginf(out[~v]).all()
        # Independent log-mass recovery in higher precision. Ignore controls
        # and synthetic initial boundaries, neither owns a camera position.
        offset = owners + np.arange(n)[:, None] * size
        groups = offset[valid]
        used = np.unique(groups)
        sums = np.full((n * size, 2), -np.inf)
        np.logaddexp.at(sums, groups, out[v].double().numpy())
        gap = np.abs(sums[used] - coarse.double().numpy().reshape(-1, 2)[used])
        assert np.isfinite(gap).all() and gap.max() < 1e-4
        results[str(scale)] = float(gap.max())
    return dict(
        seed=603195,
        requests=n,
        marks=int(valid.sum()),
        groups=len(used),
        max_log_error=results,
        selection=sha256(chosen.astype("<u4").tobytes()).hexdigest(),
    )


def main(lesson):
    t = perf_counter()
    root = bounds(10, False)
    x = d.read(p.REPORT, lesson)
    body = p.PRIVATE / "owners.bin"
    d.check(body, x["private"]["owners.bin"])
    geo, rows, sites, pairs = d.raw()
    marks = np.memmap(body, mode="r", dtype="<u2")
    assert len(marks) == geo["cells"] == x["projection"]["cells"]
    index, types, compatible = locations(rows, sites, marks)
    overall = summary(rows, index, types, compatible, pairs)
    collection = {
        k: summary(rows, index, types, compatible, pairs, group=i) for i, k in enumerate(d.NAMES)
    }
    assert overall["questions"] == d.COUNT and overall["pairs_in_selection"] == d.PAIRS
    for col in ("questions", "intervals", "legal_alternatives", "lost", "flexible"):
        assert overall[col] == sum(z[col] for z in collection.values())
    numerical_check = numerical(rows, marks)
    cost = receipt(root, t)
    assert cost["seconds"] <= 5400 and not cost["swap_bytes"]
    code = {
        k: d.digest(k)
        for k in (
            "equisymbol/phrase_reader.py",
            "research/visual_phrases/coverage.py",
            "research/formal/StreamPhrase.lean",
            str(p.PUBLIC / "theory.json"),
        )
    }
    d.save(
        OUT,
        dict(
            course=lesson,
            geometry=d.PLAN,
            theory=code,
            collection=collection,
            overall=overall,
            numerical=numerical_check,
            cost=cost,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
