"""Verify the exact draw identities and first transformed batch before extraction."""

from __future__ import annotations
import gc
import sys
import time
import torch
import numpy as np
from PIL import Image
from research.stream_legend import sha, write
from research.stream_writing_faces import PUB
from research.stream_writing_draws import (
    Draws,
    SEED,
    STEPS,
    bind,
    SHARED,
    SINGLE,
    SIZES,
    stamp,
    GROUPS,
    GROUP,
)
from research.stream_writing_teacher import grayscale, packed, processor_plane
from research.stream_writing_inventory import cpu

CHECK = PUB / "draws.json"


def run(data, replay):
    start = time.perf_counter()
    cg = cpu()
    pins = bind(data, replay)
    if CHECK.exists():
        raise FileExistsError(CHECK)
    first = None
    report = {}
    for arm in ("repeat", "faces"):
        d = Draws(data, arm, "cpu")
        order = d.order.numpy()
        assert order.shape == (STEPS, SINGLE + 4 * GROUPS)
        assert np.all(order[:, SINGLE:] < 488508)
        assert np.all(order[:, :SHARED] < 488508)
        assert (
            (order[:, SHARED:SINGLE] >= 488508).all()
            if arm == "faces"
            else (order[:, SHARED:SINGLE] < 488508).all()
        )
        torch.manual_seed(SEED)
        a, y, k, q = d.draw(0)
        assert a.shape == (512, 1, 48, 48) and a.isfinite().all() and y.shape == (448,)
        assert (k[SHARED:SINGLE] == -100).all() and (k[SINGLE:] == GROUP).all()
        assert (k[:SHARED] >= 0).all()
        assert torch.equal(d.labels[q], y)
        ids = torch.cat([torch.arange(SHARED), torch.arange(SINGLE, len(a))])
        mask = stamp(a[ids].numpy())
        spec = d.record | dict(
            transformed=stamp(a.numpy()), shared_transform=mask, style_loss=stamp(k.numpy())
        )
        report[arm] = spec
        print(arm, spec, flush=True)
        cols = order[:, SHARED:SINGLE].copy()
        if first is None:
            first = cols
        else:
            assert np.array_equal(d.labels.numpy()[first], d.labels.numpy()[cols])
            assert sum(SIZES) == 336
            assert np.all(first != cols)
            assert all(
                spec[key] == report["repeat"][key]
                for key in (
                    "labels",
                    "tiles",
                    "styles",
                    "all_labels",
                    "common",
                    "groups",
                    "shared_transform",
                    "style_loss",
                )
            )
            raw = d.layout[q]
            v = grayscale(raw)
            original, g = processor_plane([Image.fromarray(t) for t in v.numpy()])
            assert g.tolist() == [[1, 4, 4]] * SINGLE
            assert torch.equal(original, packed(v))
        del d, order, a, y, k, q
        gc.collect()
    write(
        CHECK,
        dict(
            inputs=pins,
            draws=report,
            matched=STEPS * (SINGLE - SHARED),
            checks={
                k: sha(k)
                for k in [
                    "research/check_stream_writing_draws.py",
                    "research/stream_writing_draws.py",
                    "research/train_stream_brush.py",
                    "research/stream_writing_teacher.py",
                ]
            },
            seconds=time.perf_counter() - start,
            peak=int((cg / "memory.peak").read_text()),
        ),
    )
    print("ok", sha(CHECK), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
