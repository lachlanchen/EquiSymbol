"""Cache the common optical observations once. No rotations or synthetic photos."""

from collections import defaultdict
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import torch
import numpy as np

from equisymbol.visual_dialogue import binding_eyes as v, glyph_query as g
from research.glyph_reentry import train
from research.reading_field import study as gpu

from . import source, study as s
from .study import c, pages

ARRAYS = (
    "scene",
    "question",
    "count",
    "length",
    "index",
    "best",
    "visible",
    "target",
    "slot",
)


def path(name):
    if name not in ARRAYS:
        raise ValueError(name)
    return s.W / (name + ".npy")


def training_label(boxes, truth, size):
    """Training only. Exact positive intersections also decide concealment."""
    lo = np.maximum(boxes[:, :2], truth[:2])
    hi = np.minimum(boxes[:, 2:], truth[2:])
    area = (hi - lo).clip(0).prod(1)
    overlap = area / (
        (boxes[:, 2:] - boxes[:, :2]).prod(1)
        + (truth[2] - truth[0]) * (truth[3] - truth[1])
        - area
    )
    d = (
        (boxes[:, :2] + boxes[:, 2:] - np.array(truth[:2]) - truth[2:])
        / (2.0 * np.asarray(size))
    ) ** 2
    k = int(np.lexsort((d.sum(1), -overlap))[0])
    return k, overlap[k], area == 0


def shapes(n, photos):
    return dict(
        scene=np.zeros((photos, g.COUNT, v.VISUAL + v.SPACE), np.float16),
        question=np.zeros((n, v.LIMIT, v.VISUAL), np.float16),
        count=np.zeros(n, np.int64),
        length=np.zeros(n, np.int64),
        index=np.zeros(n, np.int64),
        best=np.zeros(n, np.float32),
        visible=np.zeros((n, g.COUNT), np.bool_),
        target=np.zeros((n, v.w.DIM), np.float16),
        slot=np.zeros(n, np.int64),
    )


def collect(eye, rows, photos):
    arrays = shapes(len(rows), photos)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["slot"]].append(row)
    assert len(grouped) == photos
    start = perf_counter()
    with ZipFile(pages.IMAGES) as images:
        for slot, entries in grouped.items():
            photo = pages.member(images, entries[0])
            x = g.gray(photo)
            sheet = eye.inspect(photo)
            hidden = []
            selected = []
            for r in entries:
                assert r["rgb"] == entries[0]["rgb"]
                j = r["ordinal"]
                head = eye.inquire(source.picture(r))
                assert head.count == r["windows"]
                scene, q, n, m = v.pack(sheet, head)
                arrays["scene"][slot] = scene
                arrays["question"][j] = q
                arrays["count"][j] = n
                arrays["length"][j] = m
                arrays["slot"][j] = slot
                k, overlap, visible = training_label(sheet.boxes, r["box"], photo.size)
                arrays["index"][j] = k
                arrays["best"][j] = overlap
                arrays["visible"][j, :n] = visible
                crop = g.word(x, r["box"])
                assert c.digest(crop.tobytes()) == r["tile"]
                hidden.append(crop)
                selected.append(j)
            arrays["target"][selected] = eye.regions(hidden)[0][:, : v.w.DIM]
            if (slot + 1) % 512 == 0:
                print(
                    "photographs",
                    slot + 1,
                    len(grouped),
                    round(perf_counter() - start, 3),
                    flush=True,
                )
    for value in arrays.values():
        if not np.isfinite(value).all():
            raise FloatingPointError("Nonfinite observations")
    assert (arrays["count"] > 0).all() and (arrays["count"] > arrays["index"]).all()
    assert np.allclose(
        np.linalg.norm(arrays["target"].astype(float), axis=1), 1.0, atol=0.001
    )
    return arrays


def read(pin, device):
    r, b = s.read("observe", pin)
    tensors = {}
    assert set(r["arrays"]) == set(ARRAYS)
    for name, info in r["arrays"].items():
        value = np.load(c.check(path(name), info["sha"]), allow_pickle=False)
        assert list(value.shape) == info["shape"] and str(value.dtype) == info["dtype"]
        tensors[name] = torch.from_numpy(value).to(device)
    return tensors, r, b


def eyes(detector, matcher):
    desc, b = train.fitted("detector", detector)
    paired, pin = train.fitted("matcher", matcher)
    if (
        not desc["source"] == paired["source"] == s.SOURCE
        or paired["previous"] != detector
    ):
        raise ValueError("Unexpected eye")
    return b | pin


def main(source_pin, detector, matcher):
    t = s.begin("observe", True)
    cv2.setNumThreads(1)
    rows, r, b = source.roster(source_pin)
    b = b | eyes(detector, matcher) | s.bind(s.R / "observe.py")
    gpu_cost = {}
    with gpu.device(gpu_cost) as device:
        eye = v.Optics.load(device=device)
        arrays = collect(eye, rows, r["roster"]["photos"])
        torch.cuda.synchronize(device)
    meta = {}
    for name, value in arrays.items():
        pin = c.install(path(name), lambda fd: np.save(fd, value, allow_pickle=False))
        meta[name] = dict(sha=pin, shape=list(value.shape), dtype=str(value.dtype))
    best = arrays["best"]
    summary = dict(
        coverage=int((best >= 0.5).sum()),
        touches=int((best > 0).sum()),
        mean_best=best.mean().item(),
        no_context=int((~arrays["visible"].any(1)).sum()),
        mean_regions=arrays["count"].mean().item(),
    )
    print(summary, flush=True)
    s.publish(
        "observe",
        t,
        b,
        source=source_pin,
        detector=detector,
        matcher=matcher,
        gpu=gpu_cost,
        arrays=meta,
        roster=r["roster"],
        summary=summary,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
