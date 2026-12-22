"""Collect all fields on every released test query without evaluation labels."""

from io import BytesIO
from time import perf_counter_ns as now
from zipfile import ZipFile, ZipInfo
import sys
import cv2
import numpy as np
import torch

from equisymbol.visual_dialogue import (
    conditional_map as field,
    conditional_ink as m,
    reading,
)
from research.reading_field import study as gpu
from research.bilingual_evidence import source, frame, write, edition
from . import study as s, fit
from .study import c

PATH = s.W / "emit"
ARMS = (
    "blank",
    "question",
    "answer",
    "corrected",
    "doubled",
    "exchanged",
    "answer_foreign",
    "question_foreign",
    "exchange_question",
    "map",
    "combined",
    "combined_doubled",
    "combined_foreign",
)
NO_SPELLING = ("blank", "question", "question_foreign")
ARRAY = {
    "ids": "<i4",
    "boxes": "<i4",
    "blank": "<f4",
    "question": "<f4",
    "answer": "<f4",
    "foreign_q": "<f4",
    "foreign_y": "<f4",
    "location": "<f8",
}


def location(boxes, size, mass, atoms, device):
    """The same full affinity as search_ink.log_map at each dense candidate."""
    assert (
        atoms.shape == (len(mass), 4)
        and np.isclose(mass.sum(), 1.0)
        and mass.min() >= 0
    )
    x = torch.as_tensor(boxes / np.tile(size, 2), device=device, dtype=torch.float64)
    y = torch.as_tensor(atoms, device=device, dtype=torch.float64)
    p = torch.as_tensor(mass, device=device, dtype=torch.float64)
    u = (y[:, :2] + y[:, 2:]) * 0.5
    w = y[:, 2:] - y[:, :2]
    parts = []
    for b in x.split(2048):
        v = (b[:, :2] + b[:, 2:]) * 0.5
        h = b[:, 2:] - b[:, :2]
        d = 2 * (v[:, None] - u).abs() / (h[:, None] + w + 0.04)
        shape = 0.45 * torch.log((h[:, None] + 0.012) / (w + 0.012)).abs()
        part = torch.exp(-2 * (d + shape).sum(2))
        parts.append(torch.log(0.001 + (part * p).sum(1)))
    out = torch.cat(parts).cpu().numpy()
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite affinity")
    return out


def scores(d):
    out = field.scores(d["blank"], d["question"], d["answer"])
    e = d["foreign_y"]
    u, q, y = (out[k] for k in ARMS[:3])
    log = 1.35 * d["location"]
    out.update(
        exchanged=q + e,
        answer_foreign=u + e,
        question_foreign=u + d["foreign_q"],
        exchange_question=y + d["foreign_q"],
        map=u + log,
        combined=y + log,
        combined_doubled=(u + log) + y,
        combined_foreign=(u + e) + log,
    )
    assert tuple(out) == ARMS
    return out


def save(z, i, raw):
    f = BytesIO()
    np.savez(f, **{k: raw[k].astype(dt, copy=False) for k, dt in ARRAY.items()})
    payload = f.getvalue()
    z.writestr(ZipInfo(f"r{i:05d}.npz"), payload)
    return c.digest(payload)


def arrays(z, i, pin):
    raw = z.read(f"r{i:05d}.npz")
    assert c.digest(raw) == pin
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        assert sorted(data.files) == sorted(ARRAY)
        fields = {k: data[k] for k in ARRAY}
    n = len(fields["ids"])
    assert 1 < n <= m.SITES
    for k, v in fields.items():
        assert v.dtype.str == ARRAY[k] and v.shape == ((n, 4) if k == "boxes" else (n,))
        assert np.isfinite(v).all()
    return fields


class Original(frame.Prints):
    # The model projects normalized edges directly into the stored pixel grid.
    # This deliberately skips additional rounding onto a reduced working photo.
    def __init__(self, img):
        self.photo = self.page = img
        self.raw = {}


def question(row):
    return reading.spelled(row["question"])


def view(row, partner, a, b):
    return dict(
        question=question(row),
        answer=reading.opaque(a),
        foreign_q=question(partner),
        foreign_y=reading.opaque(b),
    )


@torch.inference_mode()
def emit(net, rows, records, packets, i, img, z):
    row = rows[i]
    j = row["donor"]
    assert i != j and i == row["ordinal"]
    a = now()
    visual = field.inspect(net, img)
    assert list(visual.view) == records[i]["view"]
    b = now()
    d = dict(ids=visual.ids, boxes=visual.boxes, blank=visual.blank)
    cue = {}
    ns = dict(image=b - a)
    for k, idx, is_q in (
        ("question", i, True),
        ("answer", i, False),
        ("foreign_q", j, True),
        ("foreign_y", j, False),
    ):
        start = now()
        strip = question(rows[idx]) if is_q else reading.opaque(packets[idx])
        pixels, delta = field.observe(
            net, visual, strip, "question" if is_q else "answer"
        )
        cue[k] = dict(
            sha=c.digest(pixels.tobytes()), present=bool((pixels < 238).any())
        )
        d[k] = delta
        ns[k] = now() - start
    begin = now()
    d["location"] = location(
        visual.boxes, img.size, *write.field(records[i]), net.sites.device
    )
    ns["affinity"] = now() - begin
    begin = now()
    out = scores(d)
    picks = Original(img).choices(visual.boxes, out)
    bounds = {
        k: field.radius((out[k], out[jj]))
        for k, jj in (("corrected", "doubled"), ("combined", "combined_doubled"))
    }
    ns["issue"] = now() - begin
    ns["all"] = now() - a
    digest = save(z, i, d)
    return dict(
        **frame.record(row),
        view=list(visual.view),
        paper=visual.frame.tolist(),
        donor=j,
        answer=records[i]["packet"],
        foreign=records[j]["packet"],
        cue=cue,
        sites=len(visual.ids),
        arrays=digest,
        arms=picks,
        proof=bounds,
        ns=ns,
    )


def load(fitted, writer):
    rows, doc, b = write.release(writer)
    info, t = fit.loaded(fitted)
    data, _ = s.read("material", info["material"])
    assert data["projection"] == doc["projection"] and len(rows) == s.earlier.N
    src = s.bind(c.M / "conditional_map.py", c.M / "search_ink.py", s.R / "emit.py")
    pins = b | t | src
    assert all(group.items() <= pins.items() for group in (b, t, src))
    return rows, doc, info, pins


def main(fitted, writer):
    tick = s.begin("emit")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows, doc, training, b = load(fitted, writer)
    records = write.answers(rows, doc)
    packets = write.packets(rows, doc)
    data = edition.original("test.zip")
    info = {}
    with gpu.device(info) as device, ZipFile(data) as photos:
        net = m.load(device=device, sha=training["weights"])
        assert sum(t.numel() for t in net.parameters()) == training["parameters"]

        def action(i, z, seen):
            img = source.photo(photos, rows[i])
            return emit(net, rows, records, packets, i, img, z)

        manifest = frame.chunks(PATH, rows, b, action, pixels=True)
    timing = frame.timing(PATH, rows, manifest | {"bindings": b}, pixels=True)
    s.publish(
        "emit",
        tick,
        b,
        fit=fitted,
        writer=writer,
        weights=training["weights"],
        timing=timing,
        gpu=info,
        projection=doc["projection"],
        parameters=training["parameters"],
        test_references=False,
        **manifest,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
