"""Pack the photograph and the corresponding printed mark without transcripts."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import cv2
import numpy as np
from equisymbol.visual_dialogue import glyph_query as g
from research.conditional_ink import material as old
from research.bilingual_evidence import source, frame, edition
from . import study as s
from .study import c

DATA = s.W / "pairs"
N = 19358
SHAPES = {
    "photos": ("u1", (4, g.H, g.W)),
    "strips": ("u1", (g.H, g.W)),
    "groups": ("<i4", ()),
}
PRIVATE = "input.jsonl.gz"


def rectangles(row, rng):
    """Clip the exact original coordinates, then round the four views outwards."""
    shape = np.asarray(row["size"], np.float64)
    p = np.clip(np.asarray(row["rectangle"], np.float64).reshape(4, 2), 0, shape)
    a, b = p.min(0), p.max(0)
    assert (b > a).all()
    v = (b - a) * [0.08, 0.16]
    shift = np.zeros((4, 4), np.float64)
    shift[1:] = rng.uniform(-1.0, 1.0, (3, 4)) * np.tile(v, 2)
    left = np.floor(np.maximum(0, a + shift[:, :2]))
    right = np.ceil(np.minimum(shape, b + shift[:, 2:]))
    assert (right > left).all()
    return np.column_stack((left, right)).astype(np.int64)


def memory(base, layout, k, n, mode):
    dtype, shape = layout[k]
    return np.memmap(base / k, dtype=dtype, shape=(n, *shape), mode=mode)


def generate(folder, rows, parent):
    n = len(rows)
    pixels = {k: memory(folder, SHAPES, k, N, "w+") for k in SHAPES}
    old_ids = memory(old.DATA, old.LAYOUT, "groups", n, "r")
    old_ink = memory(old.DATA, old.LAYOUT, "strips", n, "r")
    entries = c.consume(old.DATA / old.PRIVATE, parent["files"][old.PRIVATE])
    rng = np.random.Generator(np.random.PCG64(s.SEED - 1))
    names = Counter()
    classes = {}
    sources = set()
    order = []
    with ZipFile(edition.original("train.zip")) as z:
        for j, (r, record) in enumerate(zip(rows, entries, strict=True)):
            frame.aligned(r, record)
            assert record["slot"] == j and not r["held"]
            assert np.array_equal(old.box(r), record["extent"])
            answer = old_ink[j, -1]
            key = c.digest(answer.tobytes())
            assert key == record["issued"]
            assert classes.setdefault(key, len(classes)) == old_ids[j, -1]
            if not record["visible"]:
                assert np.all(answer == 255)
                continue
            assert answer.min() < 238
            grey = g.gray(source.photo(z, r))
            box = rectangles(r, rng)
            view = np.stack([g.word(grey, x) for x in box])
            i = len(order)
            pixels["photos"][i] = view
            pixels["strips"][i] = answer
            pixels["groups"][i] = classes[key]
            names[r["language"]] += 1
            sources.add(r["rgb"])
            order.append(
                dict(
                    slot=i,
                    original=j,
                    rgb=r["rgb"],
                    issued=key,
                    group=classes[key],
                    boxes=box.tolist(),
                    pixels=c.digest(view.tobytes()),
                )
            )
            if len(order) % 1000 == 0:
                print("paired", len(order), flush=True)
    assert len(order) == N and len(classes) == parent["distinct"][1]
    distinct = len(np.unique(pixels["groups"]))
    assert distinct == len(classes) - 1
    for v in pixels.values():
        v.flush()
    c.rows(folder / PRIVATE, order)
    return dict(
        files={p.name: c.sha(p) for p in folder.iterdir()},
        n=N,
        discarded=n - N,
        groups=distinct,
        photos=len(sources),
        languages=dict(names),
        layout=SHAPES,
        geometry_seed=s.SEED - 1,
        bytes=sum((folder / k).stat().st_size for k in SHAPES),
    )


def inspect(pin):
    doc, b = s.read("material", pin)
    assert doc["n"] == N and doc["discarded"] == 4 and doc["test_references"] is False
    assert doc["layout"] == {k: [d, list(z)] for k, (d, z) in SHAPES.items()}
    assert set(doc["files"]) == set(SHAPES) | {PRIVATE}
    for k, h in doc["files"].items():
        f = c.check(DATA / k, h)
        if k in SHAPES:
            assert memory(DATA, SHAPES, k, N, "r").nbytes == f.stat().st_size
    return doc, b


def tensors(device):
    import torch

    return {
        k: torch.as_tensor(memory(DATA, SHAPES, k, N, "c"), device=device)
        for k in SHAPES
    }


def main(parent_pin, method, proof):
    t = s.begin("material")
    assert method == s.METHOD and proof == s.PROOF
    if DATA.exists():
        raise FileExistsError("Existing pairs")
    cv2.setNumThreads(1)
    prior, b = old.inspect(parent_pin)
    rows, meta, bindings = source.rows(prior["projection"], "train")
    assert len(rows) == 19362 and meta["test_references"] is False
    assert prior["test_references"] is False and prior["counts"]["total"] == len(rows)
    b = b | bindings | s.bind(s.R / "material.py")
    with TemporaryDirectory(dir=s.W) as temp:
        folder = Path(temp) / "data"
        folder.mkdir()
        info = generate(folder, rows, prior)
        folder.rename(DATA)
    s.publish(
        "material",
        t,
        b,
        parent=parent_pin,
        projection=prior["projection"],
        test_references=False,
        opencv=cv2.__version__,
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
