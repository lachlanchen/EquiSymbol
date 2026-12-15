"""Offline archive search. Only digitized materials, no question prompts or labels."""

from __future__ import annotations
import base64
import json
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np

from radial import form_archive as archive, form_ink as ink
from radial.build_local_chronicle import INDEX, enrolled
from radial.form_material import BASE, DATA, read, sha
from radial.stream_folio import Folio
from research.chronicle_sources import save


def quantize(x):
    if not (
        x.ndim == 2
        and x.shape[1] == 128
        and np.isfinite(x).all()
        and np.max(np.abs(np.linalg.norm(x, axis=1) - 1)) < 1e-5
    ):
        raise ValueError("Expected unit vectors")
    v = np.rint(x.astype("float64") * 127).clip(-127, 127).astype("int8")
    packed = v.astype("float64")
    norms = np.linalg.norm(packed, axis=1, keepdims=True)
    if np.min(norms) <= 0:
        raise ValueError("No direction")
    return v, (packed / norms).astype("float32")


def inspect(v, low, starts, owners, pictures):
    indices = np.argsort(pictures, kind="stable")
    indices = indices[pictures[indices] >= 0][:64]
    assert np.array_equal(pictures[indices], np.arange(64))
    assert np.array_equal(owners, np.searchsorted(starts, np.arange(len(v)), "right") - 1)
    baseline, compressed = [], []
    t = perf_counter()
    for view, out in [(v, baseline), (low, compressed)]:
        for j in indices:
            score = view @ v[j]
            score[j] = -np.inf  # Remove this whole slot from every comparison.
            by_entry = np.maximum.reduceat(score, starts)
            top = np.argsort(-by_entry, kind="stable")[:5]
            assert np.isfinite(by_entry[top]).all()
            out.append(top)
    elapsed = perf_counter() - t
    a, b = map(np.array, (baseline, compressed))
    gold = owners[indices, None]

    def counts(ranks):
        hits = ranks == gold
        return dict(top1=int(hits[:, 0].sum()), top5=int(hits.sum()))

    agreement = np.sum((a[:, :, None] == b[:, None, :]), axis=(1, 2))
    report = dict(
        n=len(a),
        float32=counts(a),
        quantized=counts(b),
        top1_same=int((a[:, 0] == b[:, 0]).sum()),
        set_same=int((agreement == 5).sum()),
        order_same=int((a == b).all(axis=1).sum()),
        slots_shared=int(agreement.sum()),
        mixed_evaluation_s=elapsed,
    )
    records = [
        dict(plate=int(t), entry=int(i), original=m.tolist(), compressed=n.tolist())
        for t, i, m, n in zip(pictures[indices], gold[:, 0], a, b, strict=True)
    ]
    return report, records


def encode(book, eye):
    names = []
    starts = []
    owners = []
    addresses = []
    buffer = []
    parts = []

    def flush():
        if buffer:
            parts.append(eye.views(Folio(tuple(buffer)))["joint"].detach().cpu().numpy())
            buffer.clear()

    for i, bundle in enumerate(enrolled(book)):
        names.append([key for key, _ in bundle])
        starts.append(len(owners))
        for k, t in bundle:
            if isinstance(t, int):
                row = book["book"]["refs"][t]
                data = base64.b64decode(book["book"]["art"][row["png"]], validate=True)
                assert sha(data) == row["png"]
                cell = ink.addressed_picture(data)
                addresses.append(t)
            else:
                cell = ink.as_glyph(t)
                addresses.append(-1)
            buffer.append(cell)
            owners.append(i)
            if len(buffer) == 128:
                flush()
    flush()
    return names, np.array(starts), np.array(owners), np.array(addresses), np.concatenate(parts)


def main(pin, comparison):
    import cv2
    import torch
    from radial.stream_stroke_recurrence import from_bytes

    start = perf_counter()
    if not __debug__ or pin != INDEX or archive.NOTE.exists():
        raise ValueError("Expected original data and a new output")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    os.umask(0o077)
    results = json.loads(read(BASE / "camera/result.json", comparison))
    releases = json.loads(read(BASE / "camera/freeze.json", results["freeze"]))
    model = releases["compact"]
    eye = from_bytes(read(DATA.parent / "recurrent/eye.bin", model), model)
    pages = archive.material(pin)
    ready = perf_counter()
    names, starts, owners, addresses, v = encode(pages, eye)
    elapsed = perf_counter()
    print("encoded", tuple(v.shape), elapsed - ready, flush=True)
    assert v.shape == (21943 + 13167, 128) and len(starts) == 12328
    assert np.array_equal(addresses[addresses >= 0], np.arange(21943))
    code, rebuild = quantize(v)
    data = code.tobytes()
    clock = perf_counter()
    report, check = inspect(v, rebuild, starts, owners, addresses)
    if archive.DESCRIPTORS.exists():
        read(archive.DESCRIPTORS, sha(data))
    else:
        with archive.DESCRIPTORS.open("xb") as f:
            f.write(data)
    private = archive.LOCAL / "self_excluded.json"
    save(private, check)
    order = sha(json.dumps(names, separators=(",", ":")).encode())
    rec = dict(
        archive=INDEX,
        protocol=archive.PROTOCOL,
        eye=model,
        comparison=comparison,
        module=sha(Path(__file__).read_bytes()),
        order=order,
        source_float=sha(v.astype("<f4").tobytes()),
        vectors=sha(data),
        n=len(v),
        bytes=len(data),
        maximum_norm_error=float(np.max(np.linalg.norm(v - rebuild, axis=1))),
        sample=report,
        private=sha(private.read_bytes()),
        restore_s=ready - start,
        encode_s=elapsed - ready,
        round_s=clock - elapsed,
        seconds=perf_counter() - start,
    )
    save(archive.NOTE, rec)
    print(sha(archive.NOTE.read_bytes()), report, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
