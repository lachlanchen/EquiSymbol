"""Training-only visual measurements of the released bilingual network."""

import os
import sys
from time import perf_counter
import numpy as np
import torch

from equisymbol.visual_dialogue import conditional_ink as model, accepted_ink as a
from research.bilingual_evidence import source, frame
from research.conditional_ink import fit, material
from research.reading_field import study as gpu
from . import study as s
from .study import c

COUNT = 19362
BATCH = 24
FORMAT = np.dtype([("box", "<i4", 4), ("base", "<f4"), ("question", "<f4")])
RAW = s.W / "observations.dat"


def inputs(projection, data, base):
    rows, doc, h1 = source.rows(projection, "train")
    m, h2 = material.inspect(data)
    fitted, h3 = fit.loaded(base)
    assert fitted["material"] == data and m["projection"] == projection
    assert len(rows) == m["counts"]["total"] == COUNT and not doc["test_references"]
    roster = c.consume(material.DATA / material.PRIVATE, m["files"][material.PRIVATE])
    for i, (r, x) in enumerate(zip(rows, roster, strict=True)):
        assert i == r["ordinal"] == x["slot"] and not r["held"]
        frame.aligned(r, x)
    add = s.bind(
        s.R / "observe.py",
        "research/conditional_ink/material.py",
        "research/conditional_ink/fit.py",
        "research/reading_field/study.py",
        "research/bilingual_evidence/source.py",
        "research/bilingual_evidence/frame.py",
    )
    h = h1 | h2 | h3 | add
    assert all(parts.items() <= h.items() for parts in (h1, h2, h3, add))
    return rows, m, fitted, h


def pack(readings, inputs, sizes, pixels):
    # Edges are rounded outwards on the original, unreduced photo.
    n = len(sizes)
    raw = np.zeros((n, a.SITES), FORMAT)
    raw["box"].fill(-1)
    regions = model.fitting(readings.center, readings.span, pixels).cpu().numpy()
    valid = readings.valid.cpu().numpy()
    raw["base"] = readings.blank.cpu().numpy()
    raw["question"] = inputs.delta.cpu().numpy()
    if (
        not np.isfinite(raw["base"]).all()
        or not np.isfinite(raw["question"]).all()
        or not np.isfinite(regions).all()
        or (valid.sum(axis=1) < 2).any()
    ):
        raise ArithmeticError("Invalid visual observations")
    for j, size in enumerate(sizes):
        raw["box"][j, valid[j]] = model.enclose(regions[j, valid[j]], size)
    return raw, int(valid.sum())


@torch.inference_mode()
def read(rows, fitted, device, fd):
    net = model.load(sha=fitted["weights"], device=device)

    # Never read the training answer strip or normalised targets into the field.
    def page_tensor(x):
        dt, shape = material.LAYOUT[x]
        pos = np.memmap(
            material.DATA / x, dtype=dt, mode="c", shape=(len(rows), *shape)
        )
        if x == "strips":
            pos = pos[:, : model.QWIDTH]
        out = torch.empty(
            pos.shape, dtype=torch.as_tensor(pos[:1]).dtype, device=device
        )
        for i in range(0, len(rows), 192):
            out[i : i + 192].copy_(torch.as_tensor(pos[i : i + 192]))
        return out

    grey, colour, paper, questions = [
        page_tensor(x) for x in ("grey", "colour", "paper", "strips")
    ]
    sites = 0
    start = perf_counter()
    for i in range(0, len(rows), BATCH):
        pos = slice(i, i + BATCH)
        field = net.page(grey[pos], colour[pos], paper[pos])
        cues = net.observe(field, questions[pos], "question")
        result, count = pack(field, cues, [r["size"] for r in rows[pos]], paper[pos])
        fd.write(result.tobytes())
        sites += count
        if i % (BATCH * 80) == 0:
            print(i, sites, round(perf_counter() - start, 2), flush=True)
    return dict(questions=len(rows), sites=sites, seconds=perf_counter() - start)


def main(plan, proof, projection, data, base):
    t = s.begin("observe")
    assert (
        plan == s.PINS[str(s.A / "protocol.md")]
        and proof == s.PINS[str(s.A / "proof.json")]
    )
    rows, m, fitted, h = inputs(projection, data, base)
    assert fitted["parameters"] == 16080202 and m["counts"]["total"] == len(rows)
    perf = {}
    with RAW.open("xb") as fd:
        with gpu.device(perf) as device:
            info = read(rows, fitted, device, fd)
        fd.flush()
        os.fsync(fd.fileno())
    assert RAW.stat().st_size == len(rows) * a.SITES * FORMAT.itemsize
    s.publish(
        "observe",
        t,
        h,
        projection=projection,
        data=data,
        base=base,
        plan=plan,
        proof=proof,
        gpu=perf,
        observations=c.sha(RAW),
        bytes=RAW.stat().st_size,
        batch=BATCH,
        test_references=False,
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
