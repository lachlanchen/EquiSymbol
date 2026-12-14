"""Check all feasible intervals from frozen physical endpoint observations before scoring."""

from __future__ import annotations
from hashlib import sha256
from base64 import b64decode
import struct
from time import perf_counter
import sys
from zipfile import ZipFile

import numpy as np
from safetensors import safe_open

from radial.stream_folio import Folio
from research import emit_stream_horizon as run, audit_stream_scroll as other
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

AUDIT = run.PUBLIC / "audit.json"
CODE = "research/check_stream_horizon.py"


def decode(payload):
    b = b64decode(payload, validate=True)
    assert len(b) == 96
    values = []
    for digit in np.unpackbits(np.frombuffer(b, np.uint8)).reshape(6, 64, 2):
        number = sum(int(digit[1 << i, 0]) << i for i in range(6))
        for k, (x, y) in enumerate(digit.tolist()):
            assert x + y == 1 and x == ((k & number).bit_count() & 1)
        values.append(number)
    a, b, c, d, e, f = values
    i = (a << 12) + (b << 6) + c
    return i, i + 1 + (d << 12) + (e << 6) + f


def exhaustive(source, length):
    """Direct mass for each row, in source order. No sorting or early stopping here."""
    f = source.astype("float64")
    n = len(f)
    first = f[:, 0]
    first = first - first.max()
    first -= np.log(np.sum(np.exp(first)))
    prior = np.asarray(length, dtype=float)
    if n > 96:
        prior = np.concatenate((prior, prior[-1] + np.log(96.0) - np.log(np.arange(97, n + 1))))
    scores = np.empty(n)
    ends = np.empty(n, dtype=int)
    for begin in range(0, n, 128):
        stop = min(begin + 128, n)
        u = f[begin:stop, 2:34]
        v = f[begin:, 34:]
        x = (u @ v.T) / np.sqrt(32.0)
        x += f[None, begin:, 1]
        offsets = np.arange(n - begin)[None] - np.arange(stop - begin)[:, None]
        x += prior[np.maximum(0, offsets)]
        x[offsets < 0] = -np.inf
        ends[begin:stop] = x.argmax(1) + begin + 1
        x -= x.max(1, keepdims=True)
        scores[begin:stop] = first[begin:stop] - np.log(np.exp(x).sum(1))
    assert np.isfinite(scores).all() and (scores <= first).all()
    return first, scores, ends


def recount(row, features, length, band, archive, seen, page):
    n = len(page)
    assert features.shape == (n, 66) and np.isfinite(features).all()
    assert band.shape == (n, 96)
    valid = np.arange(n)[:, None] + np.arange(96) < n
    assert np.isfinite(band[valid]).all() and np.isneginf(band[~valid]).all()
    left, width = divmod(int(band.argmax()), 96)
    expected = {"more": (left, left + 1 + width)}
    first, scores, ends = exhaustive(features, length)
    search = row["search"]
    order = np.argsort(-first, kind="stable")
    visited = search["rows"]
    assert 1 <= visited <= n and (visited == n or visited % 4 == 0)
    assert search["evaluated"] == int(np.sum(n - order[:visited]))
    assert search["processed"] == sum(
        (n - int(np.min(group))) * len(group)
        for group in (order[i : i + 4] for i in range(0, visited, 4))
    )
    discrepancy = 0.0
    if visited < n:
        discrepancy = abs(search["next_bound"] - first[order[visited]])
        assert search["next_bound"] < search["winner"]["log_probability"]
    else:
        assert search["next_bound"] is None
    if visited > 4:
        k = (visited - 1) // 4 * 4
        assert first[order[k]] + 1e-11 >= scores[order[:k]].max()
    for arm, name, idx in (
        ("conditional", "winner", np.arange(n)),
        ("greedy", "greedy", order[:1]),
        ("four", "first_four", np.sort(order[:4])),
    ):
        k = int(idx[scores[idx].argmax()])
        j = int(ends[k])
        expected[arm] = (k, j)
        assert search[name]["span"] == dict(start=k, length=j - k)
        log = search[name]["log_probability"]
        assert log == row["answers"][arm]["log_probability"]
        discrepancy = max(discrepancy, abs(scores[k] - log))
    assert discrepancy < 1e-10 and set(expected) == set(row["answers"])
    assert band[left, width] == row["answers"]["more"]["score"]
    for key, where in expected.items():
        candidate = row["answers"][key]
        point = (other.unpack if key == "more" else decode)(candidate["packet"])
        assert where == point == (candidate["left"], candidate["right"]) and candidate["stop"] == "edge"
        part = Folio(page.cells[slice(*where)])
        assert candidate["picture"] == part.fingerprint
        canonical = struct.pack("<I", len(part)) + b"".join(
            struct.pack("<II", g.width, g.height) + g.rgba for g in part.cells
        )
        name = sha256(canonical).hexdigest()
        assert name == candidate["rgba"] and archive.read(name) == canonical
        seen.add(name)
    return float(discrepancy)


def plane(f, n, d, target):
    raw = f.read(n * d * 4)
    assert len(raw) == n * d * 4 and sha256(raw).hexdigest() == target
    return np.frombuffer(raw, "<f4").reshape(n, d)


def main(pin):
    start = perf_counter()
    cg = cpu()
    if AUDIT.exists():
        raise FileExistsError(AUDIT)
    info, items = run.sealed(pin)
    seen = set()
    with safe_open(read(run.PUBLIC / "fit.json")["file"], framework="np") as model:
        assert model.get_tensor("length").tolist() == info["head"]
    peak = 0.0
    counts = 0
    with ZipFile(run.FOLDER / "outputs.zip") as z, (run.FOLDER / "features.bin").open("rb") as f:
        for i, ((src, _, p), row) in enumerate(zip(run.requests(), items, strict=True)):
            assert all(row[k] == v for k, v in src.items())
            cols = plane(f, len(p), 66, row["features"])
            band = plane(f, len(p), 96, row["control"])
            counts += len(p) * (len(p) + 1) // 2
            peak = max(peak, recount(row, cols, info["head"], band, z, seen, p))
            if not (i + 1) % 500:
                print("replayed", i + 1, peak, flush=True)
        assert (
            f.read(1) == b""
            and len(seen) == len(z.namelist()) == info["unique"]
            and seen == set(z.namelist())
        )
    cost = receipt(cg, start)
    assert cost["seconds"] < 7200 and not cost["swap_bytes"]
    write(
        AUDIT,
        dict(
            freeze=pin,
            code=sha(CODE),
            decoder=sha("research/audit_stream_scroll.py"),
            requests=len(items),
            replies=len(items) * 4,
            uncapped_candidates=counts,
            maximum_log_discrepancy=peak,
            cost=cost,
        ),
    )
    print(sha(AUDIT), peak, counts, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
