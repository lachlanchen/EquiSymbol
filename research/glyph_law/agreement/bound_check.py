"""Recount the edge identity directly from every packed teaching pair.

Read neither the evaluation questions nor the answer ledger. This checker
does not import any writer, sampler, press, estimator or corpus builder.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
import os

import numpy as np

HERE = Path("evidence/stream-v1/page-encoder/writing/glyph-law/agreement")
HOME = Path(".local") / HERE.relative_to("evidence")
ART = Path("models/glyph-stream/pen")
BLOCK = 49152
OPS = "+-*/"
LEVELS = ("short", "medium", "long")
MATERIAL = "87afbb0136eaf50563999586338ddd3ea6f89612bd897afbd05233e26ce3d8c3"
TOTAL = "710959f64e8aef28e65a674feedefaa38d80a35356c472a666f842e6a03fe659"
LABELS = "54dda71bb430e8b860558e00f0adf7ab6f62d3b97ba5d76f03668acf5a502979"
INK = "36cccd2e0a7c58ea46e0a95aed85dad094b8a154a1ea6732b8026115509189bb"


def digest(f):
    h = sha256()
    with Path(f).open("rb") as doc:
        for row in iter(lambda: doc.read(1 << 20), b""):
            h.update(row)
    return h.hexdigest()


def counts(a):
    n = a[a > 0]
    size = int(n.sum())
    if not size:
        return 0.0
    return math.fsum(i * math.log2(size / int(i)) for i in n) / size


def slots(y):
    n, k = y.shape
    width = (y != 0).sum(1)
    assert (width >= 2).all() and k == 6 and np.all((y != 0) == (np.arange(k)[None, :] < width[:, None]))
    rows = np.arange(n)
    terms = []
    for j in range(k):
        mask = width > j
        a = y[:, j]
        b = y[rows[mask], width[mask] - 1 - j]
        joint = np.bincount(11 * width + a, minlength=77).reshape(7, 11)
        reverse = np.bincount(11 * width[mask] + b, minlength=77).reshape(7, 11)
        reverse[: j + 1, 0] = joint[: j + 1, 0]
        assert np.array_equal(joint.sum(1), reverse.sum(1))
        pair = {}
        for tag, tab in (("first", joint), ("last", reverse)):
            length = tab.sum(1)
            plain = counts(tab.sum(0))
            given = counts(tab) - counts(length)
            binary = counts(np.array([(width <= j).sum(), mask.sum()]))
            pair[tag] = dict(
                plain=plain,
                known=given,
                binary=binary,
                active=float(mask.mean()),
                length=plain - given,
                occupied=plain - given - binary,
                budget=counts(length[j + 1 :]) * float(mask.mean()),
            )
        terms.append(pair)
    return terms


def verify(y, original, errors):
    sts = slots(y)
    gap = 0
    errors.append(abs(counts(np.bincount((y != 0).sum(axis=1))) - original["entropy"]))
    for arm in ("first", "last"):
        for i, slot in enumerate(sts):
            for k, value in slot[arm].items():
                errors.append(abs(original[arm]["slots"][i][k] - value))
        for k in sts[0][arm]:
            errors.append(abs(original[arm][k] - math.fsum(s[arm][k] for s in sts)))
        gap += (1 if arm == "first" else -1) * math.fsum(s[arm]["plain"] for s in sts)
    errors.append(abs(gap - original["first_minus_last"]))
    return float(gap)


def check_text(pack):
    decoder = np.fromfile(ART / "unambiguous.i32", dtype="<i4")[pack["bank"]]
    assert sorted(decoder.tolist()) == list(range(48, 58))
    tiles = np.fromfile(ART / "paint.u8", dtype="u1").reshape(-1, 256)[pack["bank"]]
    assert len(set(map(bytes, tiles))) == 10 and list(map(bytes, tiles)) == sorted(map(bytes, tiles))
    y = pack["answers"]
    a, b = pack["terms"].astype(np.int64).T
    n = 3 * BLOCK
    assert len(a) == len(y) == 4 * n
    assert (a[-n:] % b[-n:] == 0).all()
    z = np.concatenate(
        (
            a[:n] + b[:n],
            a[n : 2 * n] - b[n : 2 * n],
            a[2 * n : 3 * n] * b[2 * n : 3 * n],
            a[-n:] // b[-n:],
        )
    )
    digits = np.append(-1, decoder - 48)[y]
    recovered = np.zeros_like(z)
    for t in digits.T:
        recovered = np.where(t >= 0, recovered * 10 + t, recovered)
    assert (digits[:, 0] > 0).all() and np.array_equal(recovered, z)
    return y


def main():
    start = perf_counter()
    file = HERE / "bound_check.json"
    cgroup = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
        -1
    ].strip("/")
    q, t = map(int, (cgroup / "cpu.max").read_text().split())
    assert not file.exists() and len(os.sched_getaffinity(0)) == 1 and q <= t
    assert int((cgroup / "memory.max").read_text()) <= 4 << 30 and not int(
        (cgroup / "memory.swap.max").read_text()
    )
    assert digest(HERE / "material.json") == MATERIAL and digest(HERE / "bound.json") == TOTAL
    ref = json.loads((HERE / "bound.json").read_bytes())
    assert ref["material"] == MATERIAL
    assert digest(HOME / "material.npz") == ref["train"]
    assert digest(ART / "paint.u8") == INK and digest(ART / "unambiguous.i32") == LABELS
    with np.load(HOME / "material.npz", allow_pickle=False) as pack:
        y = check_text(pack)
    errors = []
    pooled = verify(y, ref["all"], errors)
    op = []
    cells = []
    for j, k in enumerate(OPS):
        data = y[j * 3 * BLOCK : (j + 1) * 3 * BLOCK]
        op.append(verify(data, ref["operations"][k], errors))
        for i, b in enumerate(LEVELS):
            cells.append(verify(data[i * BLOCK : (i + 1) * BLOCK], ref["blocks"][k + "/" + b], errors))
    for name, gaps in (("given_operation", op), ("given_block", cells)):
        errors.append(abs(ref[name]["first_minus_last"] - math.fsum(gaps) / len(gaps)))
    assert max(errors) < 1e-10
    spend = perf_counter() - start
    assert spend < 300 and not int((cgroup / "memory.swap.peak").read_text())
    result = dict(
        program=digest(__file__),
        source=ref["train"],
        bound=TOTAL,
        labels=LABELS,
        tiles=INK,
        equations=len(y),
        views=17,
        checks=len(errors),
        max_abs=max(errors),
        plain=pooled,
        operation=math.fsum(op) / 4,
        block=math.fsum(cells) / 12,
        cpu=1,
        swap=0,
        seconds=spend,
        peak=int((cgroup / "memory.peak").read_text()),
    )
    with file.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
    print("terminal", digest(file), max(errors))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    main()
