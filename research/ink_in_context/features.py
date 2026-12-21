"""Represent each edited teaching page at its known slots. Exclude intact answers."""

from io import BytesIO
import sys
from time import perf_counter
from collections import Counter

import cv2
from PIL import Image
import torch
from equisymbol.visual_dialogue import ink_slots as layer, ink_context as context, ink
from research.follow_ink import machine, project
from . import compose, teacher
from .study import admission, base, publish, receive, c, R, E, M, CACHE

FILE = CACHE / "vectors.safetensors"
USES = (
    M / "ink_slots.py",
    M / "ink_context.py",
    M / "visual_quote.py",
    M / "network.py",
    M / "prompt.py",
    M / "lookback.py",
    M / "ink.py",
    R / "compose.py",
    base.R / "machine.py",
    base.R / "project.py",
    "equisymbol/visual_trace.py",
    "radial/stream_folio.py",
    "research/stream_runtime.py",
)


def prepared(picture, locations):
    """Known training boxes only. A split across a band is an input error."""
    a = layer.grey(picture)
    bands = list(layer.lines(a))
    slots = []
    for p in locations:
        x, y, r, b = p["rect"]
        if compose.press.signature(a[y:b, x:r]) != p["key"]:
            raise ValueError("Different printed mark")
        [(top, bottom)] = [
            (t.top, t.bottom) for t in bands if t.top <= y < b <= t.bottom
        ]
        slots.append(layer.Slot((x, y, r, b), (top, bottom), 0.0))
    if slots != sorted(slots, key=lambda t: (t.line, t.box[0])):
        raise ValueError("Positions out of order")
    return layer.frame(picture, slots)


@torch.inference_mode()
def project_course(trunk, proc, rows, z):
    n = len(rows)
    q = torch.empty(n, 2, 2048, dtype=torch.float32)
    k = torch.zeros(n, 2, 4, 2048, dtype=torch.float32)
    count = torch.empty(n, dtype=torch.long)
    y = torch.empty(n, 2, dtype=torch.long)
    meta = []
    stats = Counter()
    start = machine.now()
    for i, row in enumerate(rows):
        raw = compose.get(z, row["image"])
        with Image.open(BytesIO(raw)) as im:
            frame, points = prepared(im, row["locations"])
        page = context.Sheet.prepare(proc, frame, points)
        numbers = []
        for j, ask in enumerate(row["asks"]):
            a, b, t = page.features(proc, trunk, ask)
            q[i, j].copy_(a[0, 0])
            k[i, j, : len(points)].copy_(b[0])
            numbers.append(t)
        count[i] = len(points)
        y[i] = torch.tensor(row["answers"])
        meta.append((row["key"], row["image"], ink.visual_hash(frame), points, numbers))
        stats.update(
            pages=1,
            positions=len(points),
            questions=2,
            inputs=sum(numbers),
            shared_exact=int(torch.equal(*k[i])),
        )
        if (i + 1) % 128 == 0:
            print("frame", i + 1, round(machine.now() - start, 2), flush=True)
    if not (
        n == 3472
        and stats["positions"] == 10403
        and q.isfinite().all()
        and k.isfinite().all()
        and (y >= 0).all()
        and (y < count[:, None]).all()
        and (y[:, 0] != y[:, 1]).all()
    ):
        raise ArithmeticError("Incomplete teaching outputs")
    assert torch.equal(
        k.square().sum(-1) > 0,
        (torch.arange(4) < count[:, None])[:, None].expand(-1, 2, -1),
    )
    return dict(query=q, key=k, count=count, correct=y), dict(stats), meta


def main(previous):
    tick = admission("features", 20)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if FILE.exists():
        raise FileExistsError(FILE)
    setup = receive("teacher", previous)
    rows = compose.serving(setup["source"], "teaching")
    registered = c.pins(USES)
    metrics = {}
    with compose.archive(setup["source"], "course.zip") as z, machine.restore(
        metrics
    ) as trunk:
        proc = project.processor()
        start = perf_counter()
        tensors, stats, addresses = project_course(trunk, proc, rows, z)
        elapsed = perf_counter() - start
    c.verify(registered)
    mark = c.rows(CACHE / "course-vectors.jsonl.gz", addresses)
    sig = teacher.save(FILE, tensors)
    publish(
        "features",
        dict(
            **sig,
            model=metrics,
            details=stats,
            source=setup["source"],
            teacher=previous,
            addresses=mark,
            elapsed_s=elapsed,
        ),
        tick,
        E / "teacher.json",
        R / "teacher.py",
        R / "features.py",
        *USES,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
