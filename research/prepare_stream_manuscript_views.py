"""Schedule a matched continuation without assigning a name to any box."""

from __future__ import annotations

from collections import defaultdict
import math
import random
import sys
import time

import cv2
import numpy as np

from radial.stream_letterpress import deink
from research.reserve_stream_manuscripts import INVENTORY, verify, PUB
from research.stream_manuscript_sources import certify, address, rows, open_page
from research.acquire_stream_manuscripts import ROOT
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from research import train_stream_letterpress as baseline


SEED = 841301
REAL = 12
SIMULATED = 4
STEPS = 6144
N = 160
COUNT = 4096
INDEX = PUB / "views.json"
GEOMETRY = "chars.list.element.bbox_px"
BANK = ROOT / "views.npz"
PARENT = baseline.MODEL


def pins():
    expected = read(PUB.parent / "routing/camera.json")["plan"]["weights"]
    assert expected == sha(PARENT)
    return dict(original=expected, files=baseline.bindings(), code=sha(__file__))


def observations(part):
    """Read only image buffers and the nested rectangle column."""
    spec = certify(INVENTORY)
    assert part in ("train", "dev")
    selection = ("image", GEOMETRY)
    for m, v in zip(spec["assignment"], rows(list(selection)), strict=True):
        if part != m["split"] or m["original"] != m["row"]:
            continue
        blob = v["image"]["bytes"]
        assert address(blob) == m["source"]
        if any(set(c) != {"bbox_px"} for c in v["chars"]):
            raise ValueError("This stage is blind to transcriptions")
        rect = np.array([c["bbox_px"] for c in v["chars"]], dtype=np.int32).reshape(-1, 4)
        assert (
            (rect[:, :2] >= 0).all()
            and (rect[:, 2:] > 0).all()
            and (rect[:, :2] + rect[:, 2:] <= m["size"]).all()
        )
        yield m, open_page(blob), rect


def schedule(batch, spec, rng):
    # Select work-balanced or page-balanced anchors. Matrix is in pixel edge units.
    grouping = defaultdict(list)
    for j, (m, rect) in enumerate(batch):
        grouping[m["group"]].append(j)
    n = STEPS * REAL
    index = rng.integers(0, len(batch), size=n)
    works = sorted(grouping)
    balanced = rng.integers(-len(works), len(works), size=n)
    for j, name in enumerate(works):
        idx = balanced == j
        index[idx] = rng.choice(grouping[name], idx.sum())
    points = np.zeros((n, 2))
    anchored = rng.random(n) < 0.8
    wh = np.zeros_like(points)
    for i, (m, rect) in enumerate(batch):
        which = index == i
        xywh = rect if len(rect) else np.array([[0, 0, *m["size"]]])
        if not len(rect):
            anchored[which] = False
        wh[which] = m["size"]
        centers = xywh[:, :2] + 0.5 * xywh[:, 2:]
        xy = centers[rng.integers(len(centers), size=which.sum())]
        points[which] = np.where(anchored[which, None], xy, rng.random(xy.shape) * m["size"])
    assert [m["row"] for m, _ in batch] == spec["train"]
    # The on-image location of the seed letter varies, so the mean of the
    # centre targets cannot be used as a shortcut.
    shifts = N * 0.5 + rng.uniform(-60.0, 60.0, points.shape) * anchored[:, None]
    side = np.exp(rng.uniform(math.log(640.0), math.log(1664.0), n))
    scale = np.minimum(2.5, side / wh.max(1))
    angle = np.deg2rad(rng.uniform(-2.8, 2.8, n))
    cs, sn = scale * np.cos(angle), scale * np.sin(angle)
    rotation = np.stack([cs, sn, -sn, cs], axis=1).reshape(n, 2, 2)
    rotation[:, 0, 1] += rng.uniform(-0.023, 0.023, n) * scale
    rotation[:, 1, 0] += rng.uniform(-0.018, 0.018, n) * scale
    delta = shifts - (rotation @ points[:, :, None])[:, :, 0]
    forward = np.concatenate([rotation, delta[:, :, None]], axis=2)
    inv = np.linalg.inv(rotation)
    backward = np.concatenate([inv, -inv @ delta[:, :, None]], axis=2)
    assert np.allclose(rotation @ inv, np.eye(2), rtol=0, atol=2e-14)
    assert np.max(abs((inv @ shifts[:, :, None])[:, :, 0] + backward[:, :, 2] - points)) < 1e-9
    # factors and noise. Constant data drawn here, pixel noise drawn on-device.
    gain = rng.uniform(0.68, 1.34, n)
    noise = rng.uniform(0, 0.074, n)
    # Equal use of the original simulator draws in six full permutations.
    replay = np.concatenate([rng.permutation(COUNT) for _ in range(STEPS * SIMULATED // COUNT)])
    assert len(replay) == STEPS * SIMULATED and np.bincount(replay, minlength=COUNT).min() == 6

    def convert(a):
        return np.ascontiguousarray(a.reshape(STEPS, REAL, *a.shape[1:]), dtype=np.float32)

    profiles = np.stack((gain, noise), axis=1)
    d = dict(
        anchor=index.reshape(STEPS, REAL),
        forward=convert(forward),
        backward=convert(backward),
        levels=convert(profiles),
        replay=replay.reshape(STEPS, SIMULATED),
    )
    stats = dict(
        anchored=int(anchored.sum()),
        real=n,
        work_balanced=int((balanced >= 0).sum()),
        simulated=len(replay),
        work_counts={name: int(np.isin(index, grouping[name]).sum()) for name in works},
        page_usage=np.bincount(index, minlength=len(batch)).tolist(),
    )
    return d, stats


def pictures(batch):
    sizes = np.array([m["size"] for m, _, _ in batch], dtype=np.int32)
    height, width = (s + 3 for s in sizes.max(0)[::-1])
    pages = np.zeros((len(batch), height, width), np.uint8)
    coords = np.zeros((len(batch), max(len(v) for _, _, v in batch), 4), np.float32)
    for i, (m, im, rect) in enumerate(batch):
        pages[i, : im.height, : im.width] = np.rint(255 * deink(im)).astype(np.uint8)
        assert tuple(m["size"]) == im.size
        coords[i, : len(rect)] = rect
        coords[i, :, :2] += coords[i, :, 2:] * 0.5
    return dict(pages=pages, boxes=coords)


def synthetic():
    fonts = baseline.masks(1536)
    rng = random.Random(SEED)
    rand = np.random.Generator(np.random.PCG64(SEED))
    images = np.empty((COUNT, N, N), dtype=np.uint8)
    y = np.empty((COUNT, 5, N // 4, N // 4), dtype=np.float32)
    total = 0
    for j in range(COUNT):
        tile, gt = baseline.fragment(fonts, rand, rng)
        images[j] = np.rint(255 * tile).astype(np.uint8)
        y[j] = baseline.labels(gt)
        total += len(gt)
    return dict(replay_images=images, replay_targets=y), total


def restore(pin):
    if not __debug__ or not pin or sha(INDEX) != pin:
        raise ValueError("unverified schedule")
    book = read(INDEX)
    assert verify(book["admission"])["train"] == book["train"] and book["source"] == pins()
    assert sha(BANK) == book["archive"]
    with np.load(BANK, allow_pickle=False) as v:
        arrays = {k: v[k] for k in v.files}
    assert book["state"] == {key: address(v.tobytes()) for key, v in arrays.items()}
    return book, arrays


def prepare(pin):
    start = time.perf_counter()
    cg = cpu()
    cv2.setNumThreads(1)
    assert __debug__ and not INDEX.exists() and not BANK.exists()
    admitted = verify(pin)
    files = pins()
    rng = np.random.Generator(np.random.PCG64(SEED))
    fit = [(m, im, v) for m, im, v in observations("train") if m["row"] in admitted["train"]]
    views = pictures(fit)
    boxes = sum(len(v) for _, _, v in fit)
    plan, stats = schedule([(m, v) for m, _, v in fit], admitted, rng)
    del fit
    assert len(views["pages"]) == len(admitted["train"])
    print("real", views["pages"].shape, views["boxes"].shape, boxes, flush=True)
    fake, count = synthetic()
    arrays = views | plan | fake
    np.savez_compressed(BANK, **arrays)
    assert files == pins()
    write(
        INDEX,
        dict(
            admission=pin,
            train=admitted["train"],
            source=files,
            seed=SEED,
            steps=STEPS,
            exposures=stats,
            boxes=boxes,
            synthetic=COUNT,
            simulated_sites=count,
            projection=GEOMETRY,
            archive=sha(BANK),
            bytes=BANK.stat().st_size,
            state={key: address(v.tobytes()) for key, v in arrays.items()},
            sizes={key: list(v.shape) for key, v in arrays.items()},
            cost=receipt(cg, start),
        ),
    )
    del fake, views, arrays, plan
    restore(sha(INDEX))
    print("checked", sha(INDEX), flush=True)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
