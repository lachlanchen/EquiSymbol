"""One question per training page, one frozen forward observation per scale."""

import sys
import numpy as np

from . import material, study as d
from .study import c, model as f


def target(hw, box_list, size):
    """Allocate one unit to each word in the phrase, even if their widths differ."""
    h, w = hw
    x, y = size
    box = np.asarray(box_list, dtype=np.float64)

    def overlap(pixels, count, left, right):
        k = np.linspace(0, pixels, count + 1)
        return np.maximum(
            0, np.minimum(right[:, None], k[1:]) - np.maximum(left[:, None], k[:-1])
        )

    xmass = overlap(x, w, box[:, 0], box[:, 2])
    ymass = overlap(y, h, box[:, 1], box[:, 3])
    area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    parts = (ymass[:, :, None] * xmass[:, None, :]) / area[:, None, None]
    if (
        min(h, w, x, y) < 1
        or not len(box)
        or np.any(area <= 0)
        or not np.allclose(parts.sum((1, 2)), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Invalid target region")
    return parts.mean(0).astype("<f4")


def prompt(proc, page, q):
    coarse = f.plane(proc, page, f.OVERVIEW)
    return f.ask(proc, q, coarse), f.shape(coarse)


def content(scale):
    return d.STORE / (scale + ".f16")


def sample(scale, preview):
    name = d.label(scale, "observations")
    t = d.begin(name, cuda=True)
    trial = d.read(d.label(scale, "preview"), preview)
    d.original(trial["data"])
    pins = d.bind()
    if pins != trial["implementation"]:
        raise ValueError("Different acquisition or inference")
    destination = content(scale)
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        raise FileExistsError(destination)
    state = {}
    records = []

    def save(out):
        with d.restore(scale, state) as (net, proc):
            start = d.NOW()
            for r, data in material.originals(trial["data"], "train"):
                page = material.picture(data)
                req, hw = prompt(proc, page, r["question"])
                labels = target(hw, r["boxes"], r["size"])
                t0 = d.NOW()
                values = f.prefill(net, req, watch=True, cache=False).rows.cpu().numpy()
                elapsed = d.NOW() - t0
                n = int(np.prod(hw))
                if (
                    values.shape != (2, n, np.prod(f.HEADS[scale]))
                    or values.dtype != np.float16
                ):
                    raise ValueError("Unexpected activation shape")
                records.append(
                    dict(
                        id=r["id"],
                        size=r["size"],
                        hw=hw,
                        encoded=r["encoded"],
                        offset=out.tell(),
                        labels=c.digest(labels.tobytes()),
                        prompt=c.digest(c.orjson.dumps(req.ids)),
                        time_s=elapsed,
                        peak_abs=float(np.max(np.abs(values))),
                    )
                )
                out.write(values.tobytes())
                if len(records) % 128 == 0:
                    print(
                        "pages",
                        len(records),
                        "wall",
                        round(d.NOW() - start, 2),
                        flush=True,
                    )
            assert (
                len(records) == d.TRAIN_COUNT
                and len({r["id"] for r in records}) == d.TRAIN_COUNT
            )

    h = c.install(destination, save)
    manifest = c.rows(d.HOME / (name + ".jsonl.gz"), records)
    report = dict(
        data=trial["data"],
        preview=preview,
        state=state,
        contents=h,
        ledger=manifest,
        count=len(records),
        bytes=destination.stat().st_size,
        sites=sum(np.prod(r["hw"]).item() for r in records),
        peak_abs=max(r["peak_abs"] for r in records),
        forward_s=sum(r["time_s"] for r in records),
    )
    d.publish(name, report, t, pins, d.E / (d.label(scale, "preview") + ".json"))


if __name__ == "__main__":
    sample(*sys.argv[1:])
