"""Evaluate all polynomial words independently and all bounded errors modulo translation."""

from collections import Counter
from itertools import combinations, product
from math import comb
from time import perf_counter
from pathlib import Path
import numpy as np
from equisymbol import code
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt

OUTPUT = Path("evidence/stream-v1/page-encoder/writing/library/photographs/lines/symbols.json")


def direct(address, point):
    y = 0
    for j in reversed(range(4)):
        y = (y * point + (address // 13**j) % 13) % 13
    return y


def check():
    count = 13**4
    words = code.encode(np.arange(count))
    independent = np.array([[direct(k, x) for x in range(1, 9)] for k in range(count)])
    assert np.array_equal(words, independent)
    spectrum = Counter(int(np.count_nonzero(row)) for row in independent)
    assert spectrum[0] == 1 and min(k for k in spectrum if k) > 0
    assert min(k for k in spectrum if k) == 5
    a, d = code.decode(independent)
    assert np.array_equal(a, np.arange(count)) and not d.any()
    # Every interpolator is a left inverse before error screening.
    for positions, inv in zip(code.CHECKS, code._inverse, strict=True):
        ids = independent[:, positions] @ inv % 13
        assert np.array_equal(ids @ np.array([1, 13, 169, 2197]), np.arange(count))
    errors = []
    for n in range(3):
        for idx in combinations(range(8), n):
            assert any(set(idx).isdisjoint(s) for s in code.CHECKS)
            for e in product(range(1, 13), repeat=n):
                x = np.zeros(8, np.int64)
                x[list(idx)] = e
                errors.append(x)
    idx, d = code.decode(errors)
    assert not idx.any() and np.array_equal(d, np.count_nonzero(errors, axis=1))
    assert len(errors) == sum(comb(8, k) * 12**k for k in range(3))
    victim = int(np.flatnonzero(np.count_nonzero(words, axis=1) == 5)[0])
    changed = np.flatnonzero(words[victim])[:3]
    y = words[0].copy()
    y[changed] = words[victim, changed]
    wrong, d = code.decode(y)
    assert int(wrong) == victim and int(d) == 2
    return dict(
        length=8,
        symbols=13,
        labels=count,
        hard_outputs=104,
        hamming_spectrum=dict(spectrum),
        error_classes=len(errors),
        covered=count * len(errors),
        clean_subsets=len(code.CHECKS),
        beyond=dict(
            original=0, output=victim, received=y.tolist(), disagreements=3, accepted_distance=int(d)
        ),
    )


def main():
    start = perf_counter()
    root = cpu()
    if not __debug__ or OUTPUT.exists():
        raise ValueError("Expected fresh output with checks enabled")
    result = check()
    write(
        OUTPUT, dict(**result, source=sha(code.__file__), proof=sha(__file__), cost=receipt(root, start))
    )
    print(sha(OUTPUT), result)


if __name__ == "__main__":
    main()
