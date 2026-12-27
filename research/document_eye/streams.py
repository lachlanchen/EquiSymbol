"""Photograph the reading course using the fixed two-dimensional camera."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from time import perf_counter
import sys
import numpy as np
import torch
from equisymbol.document_eye import observe as v
from . import atlas as a, study as z, raw, correspond, patches, pathways as p
from .study import s, c

SENSE = "sensed.f32"
TARGET = "alignment.i16"
PAGES = "streams.gz"


def matched(frame, entry, truth):
    boxes = frame.boxes
    keep = np.flatnonzero(a.valid(truth, *entry["size"]))
    match = correspond.align(boxes, truth[keep])
    hit = match >= 0
    tgt = np.zeros((len(boxes), 2), dtype="<i2")
    tgt[:, 0] = -1
    aligned = truth[keep[match[hit]]]
    tgt[hit] = aligned[:, 4:6].astype(np.int16)
    assert (tgt[:, 1] >= 0).all() and (tgt[:, 0] < a.SIZE).all()
    labels = tgt[:, 0] >= 0
    first = frame.marks[:, 0].astype(np.int32)
    return tgt, dict(
        matched=int(hit.sum()),
        foreground=int((tgt[:, 1] > 0).sum()),
        labeled=int(labels.sum()),
        top1=int((labels & (first == tgt[:, 0])).sum()),
    )


@torch.inference_mode()
def main(pin):
    t, bound = p.start("streams", z.R / "streams.py", *p.training(), gpu=True)
    start = s.energy()
    torch.set_float32_matmul_precision("highest")
    reader, data = p.scanner(pin)
    rec = z.read("patches", data["sample"])
    by_name = defaultdict(list)
    for entry in z.lines(rec, a.PAGES):
        if entry["eligible"]:
            by_name[entry["file"]].append(entry)
    seen = set()
    file = z.source(rec["archive"])
    view = a.as_map(rec, a.BODIES, "<f4", (-1, 6))
    out = []
    total = Counter()
    tic = perf_counter()
    with ExitStack() as ctx:
        handles = patches.stage_files([SENSE, TARGET], ctx)
        visual = target = 0
        for _, name, pixels in raw.blocks(file, ("train",)):
            if name not in by_name or name in seen:
                continue
            expected = by_name[name][0]
            seen.add(name)
            assert c.digest(pixels) == expected["sha"]
            image = raw.decode(pixels, "L")
            assert list(image.size) == expected["size"]
            frame = reader.page(image)
            n = len(frame.marks)
            assert n <= v.LIMIT and np.isfinite(frame.marks).all()
            data_bytes = frame.marks.astype("<f4", copy=False).tobytes()
            handles[SENSE].write(data_bytes)
            total.update(images=1, sensed=n, capped=int(frame.before_limit > v.LIMIT))
            for r in by_name[name]:
                assert r["sha"] == expected["sha"]
                truth = view[r["start"] : r["start"] + r["n"]]
                aligned, counts = matched(frame, r, truth)
                handles[TARGET].write(aligned.tobytes())
                out.append(
                    dict(
                        **r,
                        seen=n,
                        visual=visual,
                        target=target,
                        stream=c.digest(data_bytes),
                        assignments=c.digest(aligned.tobytes()),
                        **counts,
                    )
                )
                target += n
                total.update(
                    **counts,
                    substitutions=int(n == 0),
                    no_marked=int(counts["foreground"] == 0),
                    questions=1,
                    supervised=n,
                    clean=min(v.LIMIT, len(truth)),
                    positive=int(truth[: v.LIMIT, 5].sum()),
                    asks=r["q"],
                )
            visual += n
            if len(seen) % 128 == 0:
                print(
                    "observed",
                    len(seen),
                    "/",
                    len(by_name),
                    total["sensed"],
                    "sites",
                    round(perf_counter() - tic, 3),
                    "s",
                    torch.cuda.max_memory_allocated() >> 20,
                    flush=True,
                )
        assert seen == set(by_name) and len(out) == rec["counts"]["read"]
        files = patches.publish_files(handles)
    out.sort(key=lambda r: r["i"])
    files[PAGES] = c.rows(z.W / PAGES, out)
    assert (z.W / SENSE).stat().st_size == 4 * visual * v.CHANNELS
    assert (z.W / TARGET).stat().st_size == 4 * target
    z.publish(
        "streams",
        t,
        bound,
        files=files,
        counts=total,
        original=data["sample"],
        calibration=pin,
        reservation=rec["sample"],
        measure=s.measure(start),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
