"""Packed visual stimuli. No label-bearing test projection is imported."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import cv2
import numpy as np
from equisymbol.visual_dialogue import conditional_ink as m, reading
from research.bilingual_evidence import source, frame, edition
from . import study as s
from .study import c

DATA = s.W / "training"
LAYOUT = {
    "grey": ("u1", (1, m.SIDE, m.SIDE)),
    "colour": ("u1", (2, m.SMALL, m.SMALL)),
    "paper": ("<f4", (4,)),
    "label": ("<f4", (4,)),
    "strips": ("u1", (m.QWIDTH + 1, m.g.H, m.g.W)),
    "groups": ("<i4", (2,)),
}
PRIVATE = "input.jsonl.gz"


def box(record):
    raw = np.asarray(record["rectangle"])
    if (
        raw.shape != (8,)
        or raw.dtype.kind not in ("i", "f", "u")
        or not np.isfinite(raw).all()
    ):
        return None
    pts = raw.reshape(4, 2).astype(np.float64)
    size = np.asarray(record["size"])
    v = np.minimum(np.maximum(pts, 0), size) / size
    lo, hi = v.min(0), v.max(0)
    return None if (lo >= hi).any() else np.r_[lo, hi]


def picture(row, extent, groups):
    prompt = row["question"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
        return None
    q = m.question(reading.spelled(prompt))
    if q is None:
        return None
    target = row["target"]
    a = None
    if isinstance(target, str) and target.strip() and len(target) <= 8192:
        a = m.answer(reading.spelled(target))
    x = m.cue(a, 1)
    keys = (c.digest(q.tobytes()), c.digest(x.tobytes()))
    ids = [d.setdefault(k, len(d)) for d, k in zip(groups, keys, strict=True)]
    strips = np.concatenate((q, x), axis=0)
    return (
        dict(
            input=keys[0], issued=keys[1], visible=a is not None, extent=extent.tolist()
        ),
        strips,
        ids,
    )


def generate(folder, rows):
    counts = Counter()
    names = Counter()
    groups = ({}, {})
    order = []
    photos_seen = set()
    skipped = []
    path = edition.original("train.zip")
    with ZipFile(path) as archive, ExitStack() as stack:
        fds = {k: stack.enter_context((folder / k).open("xb")) for k in LAYOUT}
        for r in rows:
            rect = box(r)
            prompt = None if r["held"] or rect is None else picture(r, rect, groups)
            if prompt is None:
                label = (
                    "held" if r["held"] else "outside" if rect is None else "question"
                )
                skipped.append(dict(ordinal=r["ordinal"], reason=label))
                counts[label] += 1
                continue
            row, strips, ids = prompt
            pic = frame.plane(source.photo(archive, r))
            y, colour, paper = m.photograph(pic)
            info = frame.record(r)
            photos_seen.add(r["rgb"])
            arrays = dict(
                grey=y,
                colour=colour,
                paper=paper,
                label=rect,
                strips=strips,
                groups=ids,
            )
            assert arrays.keys() == LAYOUT.keys()
            for k, (dtype, shape) in LAYOUT.items():
                v = np.ascontiguousarray(arrays[k], dtype=dtype)
                if v.shape != shape or fds[k].write(memoryview(v)) != v.nbytes:
                    raise ValueError("Changed training format")
            order.append(dict(slot=len(order), **info, **row))
            counts["total"] += 1
            counts["empty_answer"] += int(not row["visible"])
            counts["reduced"] += int(pic.size != tuple(r["size"]))
            names[r["language"]] += 1
            if len(order) % 1000 == 0:
                print("stored", len(order), flush=True)
        for f in fds.values():
            f.flush()
            os.fsync(f.fileno())
    assert len(order) + len(skipped) == len(rows) and len(order) > 1
    c.rows(folder / PRIVATE, order)
    c.rows(folder / "omitted.jsonl.gz", skipped)
    files = {p.name: c.sha(p) for p in folder.iterdir()}
    return dict(
        files=files,
        layout=LAYOUT,
        photos=len(photos_seen),
        languages=dict(names),
        counts=dict(counts),
        distinct=[len(x) for x in groups],
        array_bytes=sum((folder / k).stat().st_size for k in LAYOUT),
    )


def inspect(pin):
    doc, b = s.read("material", pin)
    files = doc["files"]
    n = doc["counts"]["total"]
    assert doc["layout"] == {k: [d, list(z)] for k, (d, z) in LAYOUT.items()}
    assert set(files) == set(LAYOUT) | {PRIVATE, "omitted.jsonl.gz"}
    for k, h in files.items():
        file = c.check(DATA / k, h)
        if k in LAYOUT:
            dtype, shape = LAYOUT[k]
            assert file.stat().st_size == n * np.prod(shape) * np.dtype(dtype).itemsize
    return doc, b


def tensors(n, device):
    import torch

    out = {}
    for k, (dtype, shape) in LAYOUT.items():
        mapped = np.memmap(DATA / k, dtype=dtype, mode="c", shape=(n, *shape))
        fill = torch.as_tensor(mapped)
        value = torch.empty(fill.shape, dtype=fill.dtype, device=device)
        for i in range(0, n, 256):
            value[i : i + 256].copy_(fill[i : i + 256])
        out[k] = value
        del fill, mapped
    return out


def main(projection, method, proof):
    t = s.begin("material")
    assert method == s.METHOD and proof == s.PROOF
    if DATA.exists():
        raise FileExistsError("Packed training material")
    cv2.setNumThreads(1)
    rows, doc, b = source.rows(projection, "train")
    assert len(rows) == 19362 and doc["test_references"] is False
    b = b | s.bind(s.R / "material.py", source.s.R / "frame.py")
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "pack"
        folder.mkdir()
        data = generate(folder, rows)
        assert data["counts"].get("held", 0) == doc["held_training"]
        folder.rename(DATA)
    s.publish(
        "material",
        t,
        b,
        projection=projection,
        method=method,
        proof=proof,
        opencv=cv2.__version__,
        test_references=False,
        **data,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
