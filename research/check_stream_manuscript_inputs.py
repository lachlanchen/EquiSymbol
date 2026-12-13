"""CPU-only reconstruction of the first and last batches and one original FIT reading."""

import time
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from research import train_stream_manuscript_detector as train
from research import emit_stream_manuscripts as outputs
from research import train_stream_letterpress as base
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt
from research.prepare_stream_manuscript_views import observations, PARENT, INDEX, PUB, restore
from radial.stream_manuscript import Manuscript
from radial.stream_folio import Folio

REPORT = PUB / "inputs.json"


def geometry(arrays):
    t = train.Views(arrays, "cpu")
    points = []
    pixel = []
    no_holes = 0
    for i in [0, train.STEPS - 1]:
        x, y = t.draw(i)
        assert torch.isfinite(x).all() and torch.isfinite(y).all() and x.min() >= 0 and x.max() <= 1
        for j, ix in enumerate(arrays["anchor"][i]):
            boxes = arrays["boxes"][ix]
            boxes = boxes[boxes[:, 2] > 0]
            A = arrays["forward"][i, j]
            X = boxes[:, :2, None] + 0.5 * boxes[:, 2:, None] * np.array(
                [[1, -1, -1, 1], [1, 1, -1, -1]], np.float32
            )
            Z = (A[:, :2] @ X) + A[:, 2, None]
            lft, rgt = Z.min(-1), Z.max(-1)
            ref = base.labels(np.column_stack(((lft + rgt) * 0.5, rgt - lft)))
            py = y[j].numpy()
            # Allow FP32 corners to straddle the 0.32 assignment surface.
            different = (ref[0] > 0) != (py[0] > 0)
            no_holes += int(different.sum())
            points.append(float(abs(ref - py)[:, ~different].max()))
            if different.any():
                cut = np.maximum(ref[0], py[0])[different]
                assert np.max(abs(cut - np.exp(-10 * 0.32**2))) < 0.0001
            image = arrays["pages"][ix].astype(np.float32) / 255
            inv = arrays["backward"][i, j]
            Q = inv.copy()
            Q[:, 2] += 0.5 * inv[:, :2].sum(1) - 0.5
            expected = cv2.warpAffine(
                image, Q, (train.N, train.N), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            )
            actual = train.pull(torch.from_numpy(image[None]), torch.from_numpy(inv[None]), t.plane)[
                0, 0
            ].numpy()
            pixel.append(float(abs(actual - expected).max()))
        for j, ix in enumerate(arrays["replay"][i]):
            assert np.array_equal(y[train.REAL + j].numpy(), arrays["replay_targets"][ix])
            assert np.array_equal(
                (x[train.REAL + j, 0].numpy() * 255).round(), arrays["replay_images"][ix]
            )
    assert max(points) < 0.001 and max(pixel) < 0.034
    return dict(
        views=len(points),
        replays=8,
        heat_box_delta=max(points),
        flips_at_boundary=no_holes,
        pixel_interpolation_delta=max(pixel),
    )


def run(pin):
    start = time.perf_counter()
    c = cpu()
    cv2.setNumThreads(1)
    assert not REPORT.exists() and __debug__
    spec, arrays = restore(pin)
    check = geometry(arrays)
    del arrays
    m, page, rect = next(observations("train"))
    assert m["row"] == spec["train"][0] and sha(INDEX) == pin
    config = outputs.original()
    layer = Manuscript.load(PARENT, spec["source"]["original"], config["policy"])
    bank = outputs.type_reader(config)
    joints = outputs.channels()
    rec = outputs.collect(page, layer, bank, joints, store=False)
    live = layer(page)
    assert rec["surface"] == live.glyphs.fingerprint
    assert rec["text"] == live.suggest(bank).project(suggestions=True)
    assert all(len(live.glyphs) == v["local"] for v in rec["transfer"].values())
    assert len(live.glyphs)
    empty = outputs.collect(Image.new("RGB", (192, 192), "white"), layer, bank, joints, store=False)
    assert empty["surface"] == Folio(()).fingerprint and not empty["marks"]
    write(
        REPORT,
        dict(
            views=pin,
            dependencies=outputs.dependencies(),
            code=sha(__file__),
            source=m["source"],
            row=m["row"],
            labels=len(rect),
            raw=rec["surface"],
            streams=rec["transfer"],
            times=rec["times"],
            empty=empty["transfer"],
            geometry=check,
            cost=receipt(c, start),
        ),
    )
    print("checked", sha(REPORT), len(live.glyphs), check)


if __name__ == "__main__":
    run(*sys.argv[1:])
