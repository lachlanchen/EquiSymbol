"""Independently rebuild training addresses, schedules and exposure indicators, then run the typed control."""

from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter
import numpy as np

from research.line_context import collect, screens, train, typed, reprint
from research.line_eye import material
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write

OUTPUT = train.PUBLIC / "checks.json"


def permutation(labels, meta):
    """Enumerate identity groups rather than broadcasting one gather expression."""
    groups = np.bincount(labels)
    groups[:2] = 0
    ids = np.arange(len(labels), dtype="i4")
    valid = ids[labels > 1]
    ranked = valid[np.argsort(labels[valid], kind="mergesort")]
    sets = np.split(ranked, groups.cumsum()[:-1])
    assert len(sets) == len(groups)
    assert all(len(k) == groups[j] and np.all(labels[k] == j) for j, k in enumerate(sets))
    kept = 0
    for epoch, row in enumerate(meta):
        checks = row["rotation"]
        shifts = np.random.default_rng(8125244 + 100003 + epoch).integers(0, np.clip(groups, 1, None))
        assert sha256(shifts.tobytes()).hexdigest() == checks["shifts"]
        target = ids.copy()
        for seq, n in zip(sets, shifts, strict=True):
            if n:
                target[seq[:-n]] = seq[n:]
                target[seq[-n:]] = seq[:n]
        assert np.array_equal(labels[target], labels)
        assert sha256(target.tobytes()).hexdigest() == checks["mapping"]
        matches = int(np.count_nonzero(target[valid] == valid))
        assert checks["sites"] == len(valid) and matches == checks["unchanged"]
        kept += matches
    return dict(
        sites=len(valid),
        identities=int(np.count_nonzero(groups)),
        singletons=int((groups == 1).sum()),
        fixed=kept,
        total=len(valid) * len(meta),
        rate=kept / (len(valid) * len(meta)),
    )


def positions(folder, matrix):
    a = np.fromfile(folder / "centers.f32", dtype="<f4").reshape(*matrix.shape, 2)
    x, w = np.moveaxis(a, 2, 0)
    assert np.isfinite(a).all() and np.all(x >= 0) and np.all(x < material.WIDTH)
    assert np.array_equal(w > 0, matrix > 0)
    assert np.all((matrix[:, 1:] == 0) | (x[:, 1:] // 2 > x[:, :-1] // 2))
    return a


def seen(queries, matrix):
    alphabet = material.support()
    relevant = {material.canonical(q) for _, q in queries}
    assert "" not in relevant
    same = set()
    includes = set()
    sizes = sorted(Counter(map(len, relevant)))
    for line in matrix:
        s = material.canonical("".join(alphabet[j - 1] for j in line[: np.count_nonzero(line)].tolist()))
        if s in relevant:
            same.add(s)
        # Check all normalized requests as contiguous spans within each line.
        for size in sizes:
            if size > len(s):
                break
            for j in range(len(s) - size + 1):
                token = s[j : j + size]
                if token in relevant:
                    includes.add(token)
    longer = {k for k in relevant if len(k) > material.CAP}
    return dict(
        normalized=len(relevant),
        longer_than_cap=len(longer),
        complete_line=len(same),
        within_line=len(includes),
    )


def main(*pins):
    t = perf_counter()
    cg = cpu()
    if OUTPUT.exists() or typed.NOTE.exists():
        raise FileExistsError("Preserve first outputs")
    fits = collect.verify_fits(pins)
    material.verify(train.old.TRAIN)
    reprint.verify(collect.MATERIAL)
    labels = np.fromfile(material.STORE / "labels.u16", dtype="<u2").reshape(train.N, material.CAP)
    assert (labels > 0).sum() == train.LENGTH
    native = positions(material.STORE, labels)
    revised = positions(reprint.PAIR, labels)
    alt = int(np.sum((native != revised).any(axis=(1, 2))))
    del native, revised
    stats = permutation(labels.ravel(), fits["rotate"]["history"])
    screen = seen(list(screens.text_inputs()), labels)
    for epoch, record in enumerate(fits["repeat"]["history"]):
        first = np.random.default_rng(8125244 + epoch).permutation(train.N)
        assert sha256(first.tobytes()).hexdigest() == record["order"]
    typed.main(collect.BROWSER)
    cost = receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    info = dict(
        inputs=collect.binding(pins),
        stats=stats,
        changed_centers=alt,
        second=screen,
        cost=cost,
        script=sha(__file__),
        typed=sha(typed.NOTE),
    )
    write(OUTPUT, info)
    print("verified", sha(OUTPUT), stats, screen, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
