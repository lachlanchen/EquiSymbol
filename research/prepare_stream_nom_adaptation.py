"""Anonymous Hán-Nôm training rows bound to a fixed optical alphabet."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
from radial.stream_folio import Glyph
from radial.stream_typebank import pair
from radial.stream_nom_reader import reconstruct
from research import build_stream_nom_reader as fixed
from research.build_stream_nom_reader import corpus, data, torch, cpu, receipt
from research.stream_legend import read, write, sha

PLAN = "4b996b7f2a0b63f61971f62e373a5feae8b9f5ed131c79e40874072a886b17fc"
PUBLIC = data.PUB / "adaptation"
PRIVATE = data.PRIVATE / "adaptation"
SAMPLES = PRIVATE / "fit.npz"
ORDER = PRIVATE / "boxes.json"
CHOICE = PUBLIC / "materials.json"


def inventory(choice):
    state = fixed.verify(choice)
    with np.load(fixed.CODES, allow_pickle=False) as f:
        symbols = f["letters"].tobytes().decode("utf-8")
        descriptors = reconstruct(torch.from_numpy(f["rows"]))
    assert descriptors.shape == (len(symbols), 128) and len(set(symbols)) == state["rows"] == len(
        symbols
    )
    return state, symbols, descriptors


def sources(choice):
    if not __debug__ or sha(PUBLIC / "design.md") != PLAN:
        raise ValueError("unregistered study")
    doc, symbols, descriptors = inventory(choice)
    files = [
        Path("research") / p
        for p in [
            "prepare_stream_nom_adaptation.py",
            "build_stream_nom_reader.py",
            "stream_manuscript_sources.py",
            "stream_nom_type.py",
            "stream_manuscript_order.py",
        ]
    ] + [
        Path("radial") / ("stream_" + p + ".py")
        for p in ("atlas", "folio", "nom_reader", "typebank", "factor_code")
    ]
    pins = dict(
        registration=PLAN,
        bank=choice,
        codes=doc["codes"],
        encoder=fixed.first.original()["reference"]["encoder"],
        pages=fixed.INVENTORY,
        fonts=fixed.SOURCE,
        modules={str(p): sha(p) for p in files},
    )
    return pins, symbols, descriptors


def cut(scan, raw):
    if len(raw) != 4 or any(int(q) != q for q in raw):
        raise ValueError("invalid rectangle")
    x, y, w, h = map(int, raw)
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > scan.width or y + h > scan.height:
        raise ValueError("outside manuscript")
    sample = Glyph.from_image(scan.crop((x, y, x + w, y + h)))
    return pair(sample)[1]


def examples(symbols, original):
    ids = {s: i for i, s in enumerate(symbols)}
    records = []
    counter = Counter()
    views = []
    labels = []
    groups = Counter()
    all_chars = set()
    for meta, blob, row in original:
        assert meta["split"] == "train" and corpus.address(blob) == meta["source"]
        scan = corpus.open_page(blob)
        matches = []
        groups[meta["group"]] += 1
        for pos, ch in enumerate(row["chars"]):
            counter["locations"] += 1
            c = ch["text"] or ""
            if len(c) != 1:
                counter["non_scalar"] += 1
                continue
            all_chars.add(c)
            if c not in ids:
                counter["not_in_bank"] += 1
                continue
            pixel = cut(scan, ch["bbox_px"])
            j = ids[c]
            matches.append([pos, j, sha256(pixel.tobytes()).hexdigest()])
            labels.append(j)
            views.append(pixel)
            counter["retained"] += 1
            counter["supplementary"] += int(ord(c) > 65535)
            counter["uncertain"] += int(bool(ch["uncertain"]))
            if not pixel.any():
                counter["blank"] += 1
        records.append(dict(source=meta["source"], matches=matches))
    x, y = np.stack(views), np.asarray(labels, dtype=np.int32)
    assert counter["locations"] == len(x) + counter["non_scalar"] + counter["not_in_bank"]
    info = dict(
        pages=len(records),
        groups=len(groups),
        identities=len(all_chars),
        retained_identities=len(set(labels)),
        **counter,
    )
    return x, y, records, info


def faces(symbols):
    meta, pixels, idx, face, book = data.read_assets(fixed.SOURCE, names=True)
    assert book.startswith(symbols)
    use = idx < len(symbols)
    return (
        pixels[use],
        idx[use].astype(np.int32),
        dict(
            samples=int(use.sum()),
            identities=len(np.unique(idx[use])),
            counts=np.bincount(face[use]).tolist(),
        ),
    )


def prepare(plan, choice):
    t = time.perf_counter()
    root = cpu()
    if plan != PLAN or CHOICE.exists() or SAMPLES.exists():
        raise ValueError("need registered, fresh study")
    pins, symbols, _ = sources(choice)
    x, y, records, summary = examples(symbols, corpus.examples(fixed.INVENTORY, "train", targets=True))
    assert summary["pages"] == 197 and summary["locations"] == 25082 and summary["groups"] == 8
    tx, ty, printed = faces(symbols)
    assert len(x) == len(y) > 0 and len(tx) == len(ty) > 0
    PRIVATE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SAMPLES, real=x, label=y, fonts=tx, addresses=ty)
    write(ORDER, records)
    assert sources(choice)[0] == pins
    body = dict(
        bindings=pins,
        size=len(symbols),
        real=summary,
        printed=printed,
        union=len(np.union1d(y, ty)),
        samples_sha=sha(SAMPLES),
        order_sha=sha(ORDER),
        compressed_bytes=SAMPLES.stat().st_size,
        cost=receipt(root, t),
    )
    write(CHOICE, body)
    print(sha(CHOICE), summary, printed, flush=True)


def verify(pin):
    if not __debug__ or sha(CHOICE) != pin:
        raise ValueError("training projection not authenticated")
    m = read(CHOICE)
    tags, syms, rows = sources(m["bindings"]["bank"])
    if tags != m["bindings"] or m["samples_sha"] != sha(SAMPLES) or m["order_sha"] != sha(ORDER):
        raise ValueError("changed source")
    return m, syms, rows


if __name__ == "__main__":
    prepare(*sys.argv[1:])
