"""Run the unmodified eye on the training photos. No supplied character boundaries."""

from collections import Counter
import sys
from time import perf_counter

import numpy as np
import torch
from research.ink_span import weights
from research.twin_print import draw
from equisymbol.branches import forms, optics
from equisymbol.visual_dialogue.ink import visual_hash
from . import study as a
from .study import s, c, b


@torch.inference_mode()
def main(pin):
    t, bound = a.begin(
        "course",
        a.path("roster"),
        a.R / "course.py",
        b.S / "forms.py",
        "research/twin_print/draw.py",
        c.check(draw.FONT, draw.DIGEST),
        s.file("scan"),
        *b.model_files(),
        gpu=True,
    )
    data = a.read("roster", pin)
    cases = list(c.consume(a.W / "train.gz", data["files"]["train.gz"]))
    assert len(cases) == data["training"]
    assert b.prior()["total"] == 85836590
    meter = s.energy()
    cam = weights.optical(b.optical()).cuda().eval()
    start = perf_counter()
    qc = Counter()
    counts = Counter()
    pos = 0
    ids = []

    def compile(out):
        nonlocal pos
        for i, row in enumerate(cases):
            parts = row["fields"]
            views = []
            for face in range(2):
                page, ranges = forms.print_page(parts, face)
                assert optics.fields(page) == tuple(ranges)
                try:
                    entry = optics.read_scan(cam, page)
                except optics.Unreadable as err:
                    qc[str(err)] += 1
                    break
                assert len(entry.widths) == len(parts)
                views.append(
                    (
                        dict(
                            id=row["id"],
                            doc=row["doc"],
                            genre=row["genre"],
                            choice=row["index"],
                            widths=entry.widths,
                            face=face,
                            source=visual_hash(page),
                        ),
                        entry.vectors.detach().cpu().float().numpy(),
                    )
                )
            if len(views) == 2:
                counts[row["genre"]] += 1
                for v, x in views:
                    assert x.shape == (sum(v["widths"]), 96) and np.isfinite(x).all()
                    ids.append(v | dict(offset=pos))
                    out.write(x.astype("<f4", copy=False).tobytes())
                    pos += len(x)
            if i % 500 == 499:
                print(
                    i + 1, len(ids), pos, round(perf_counter() - start, 2), flush=True
                )

    stream = "eye.f32"
    log = "manifest.gz"
    files = {stream: c.install(a.W / stream, compile), log: c.rows(a.W / log, ids)}
    assert (a.W / stream).stat().st_size == pos * 96 * 4
    assert pos and sum(qc.values()) + sum(counts.values()) == len(cases)
    assert len(ids) == 2 * sum(counts.values())
    assert len(set(v["id"] for v in ids)) == sum(counts.values())
    for item, back in zip(ids, c.consume(a.W / log, files[log]), strict=True):
        assert c.orjson.dumps(item, option=c.orjson.OPT_SORT_KEYS) == c.orjson.dumps(
            back, option=c.orjson.OPT_SORT_KEYS
        )
    a.emit(
        "course",
        t,
        bound,
        roster=pin,
        files=files,
        positions=pos,
        images=len(ids),
        admitted=counts,
        excluded=qc,
        inputs=len(cases),
        scan=b.old.OPTICS,
        whole=b.WHOLE,
        board=s.measure(meter),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
