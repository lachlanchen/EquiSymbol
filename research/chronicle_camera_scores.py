"""Opaque top-five decisions against the same actual pictures on one CPU."""

from __future__ import annotations

import sys
from time import perf_counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
import cv2

from radial.stream_stroke_recurrence import from_bytes
from radial.stream_typebank import Matcher
from radial.stream_folio import Folio
from radial.stream_shelf import file_hash
from research import chronicle_camera_data as data
from research import chronicle_sources as src
from research import emit_stream_stroke_recurrence as earlier
from research import train_stream_typebank as trained

METHODS = ("central", "full", "compact")
SEAL = data.PUBLIC / "freeze.json"
OUTPUT = data.LOCAL / "observed"
BATCH = 128


def embedding(eye, cells):
    if eye is None:
        return np.stack([data.tight(c) for c in cells]).astype(np.float32)
    return eye.views(Folio(tuple(cells)))["joint"].numpy()


def encode(eye, index, bank):
    def step(chunk):
        return embedding(eye, [data.glyph(bank, k) for k in chunk])

    return np.concatenate([step(index[i : i + BATCH]) for i in range(0, len(index), BATCH)])


def decide(pictures, starts, v):
    """One maximum per page. Repeated pictures never consume top-k positions."""
    scores = np.matmul(v, pictures.T)
    pages = np.maximum.reduceat(scores, starts, axis=1)
    ranking = np.argsort(-pages, axis=1, kind="stable")[:, :5]
    best = np.take_along_axis(pages, ranking, axis=1)
    u = starts[ranking[:, 0]]
    ends = np.r_[starts[1:], len(pictures)]
    offsets = np.arange(int(max(ends - starts)))
    ids = u[:, None] + offsets
    local = np.take_along_axis(scores, np.minimum(ids, len(pictures) - 1), axis=1)
    local[ids >= ends[ranking[:, 0], None]] = -np.inf
    chosen = u + local.argmax(1)
    assert np.array_equal(scores[np.arange(len(chosen)), chosen], best[:, 0])
    margin = best[:, 0].astype(np.float64) - best[:, 1]
    confidence = np.minimum(best[:, 0], 5 * margin)
    return dict(
        top=ranking.astype(np.int32),
        similarity=best,
        margin=margin,
        value=confidence,
        source=chosen.astype(np.int32),
    )


def run(method, eye, board, observations, bank):
    t = perf_counter()
    index = [h for row in board for h in row]
    starts = np.cumsum([0] + [len(row) for row in board[:-1]])
    assert len(board) >= 5 and all(board)
    pictures = encode(eye, index, bank)
    limit = perf_counter()
    queries = encode(eye, observations, bank)
    ranked = perf_counter()
    blocks = [decide(pictures, starts, queries[i : i + BATCH]) for i in range(0, len(queries), BATCH)]
    raw = {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}
    tick = perf_counter()
    assert all(np.isfinite(a).all() for a in raw.values())
    assert np.all(raw["margin"] >= 0)
    out = OUTPUT / (method + ".npz")
    np.savez_compressed(out, **raw)
    # Single-item timing includes full conversion and every page comparison.
    intervals = []
    changes = 0
    d = 0.0
    for i, key in enumerate(observations[:128]):
        cell = data.glyph(bank, key)
        v = perf_counter()
        y = decide(pictures, starts, embedding(eye, [cell]))
        intervals.append(perf_counter() - v)
        changes += int(y["top"][0, 0] != raw["top"][i, 0])
        d = max(d, float(abs(y["similarity"][0, 0] - raw["similarity"][i, 0])))
    save = OUTPUT / (method + "-times.json")
    src.save(save, intervals)
    if method == "compact":
        path = OUTPUT / "compact.f32"
        with path.open("xb") as handle:
            handle.write(pictures.astype("<f4", copy=False).tobytes())
    return dict(
        rows=len(observations),
        pictures=len(index),
        dimensions=pictures.shape[1],
        index_bytes=pictures.nbytes,
        index_s=limit - t,
        queries_s=ranked - limit,
        rank_s=tick - ranked,
        median_s=float(np.median(intervals)),
        p95_s=float(np.quantile(intervals, 0.95)),
        changes=changes,
        difference=d,
        elapsed_s=perf_counter() - t,
    )


def methods():
    files = (
        data.__file__,
        __file__,
        earlier.__file__,
        trained.__file__,
        "radial/stream_stroke_recurrence.py",
        "radial/stream_typebank.py",
        "radial/stream_folio.py",
    )
    return {str(Path(k).resolve().relative_to(Path.cwd())): file_hash(k) for k in files}


def main(source, freeze):
    start = perf_counter()
    if not __debug__ or SEAL.exists() or OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    roster = data.frozen(source)
    if not src.unpack(data.RECEIPT)["authorized"]:
        raise ValueError("Insufficient families")
    data.corp.assert_hash(earlier.FREEZE, freeze)
    b = src.unpack(earlier.FREEZE)
    full, _ = trained.restore(b["large"])
    bank = from_bytes(earlier.BINARY.read_bytes(), b["package"])
    assert b["package_bytes"] == 35448
    models = (None, Matcher(full), bank)
    OUTPUT.mkdir(parents=True)
    code = methods()
    results = {}
    with ZipFile(data.PICTURES) as z:
        for name, eye in zip(METHODS, models, strict=True):
            results[name] = run(name, eye, roster["board"], roster["observations"], z)
            print("closed", name, results[name], flush=True)
    assert code == methods()
    receipt = dict(
        source=source,
        eyes=freeze,
        full=b["large"],
        compact=b["package"],
        costs=results,
        sources=code,
        seconds=perf_counter() - start,
        files={f.name: file_hash(f) for f in sorted(OUTPUT.iterdir())},
    )
    src.save(SEAL, receipt)
    print("sealed", file_hash(SEAL), receipt["seconds"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
