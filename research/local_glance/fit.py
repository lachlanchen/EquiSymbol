"""Fit one coefficient from the first 4,096 real lines and their original training ink."""

from collections import Counter
from time import perf_counter
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from research.writing_hands import ink
from . import study as s
from .study import c, gl

COUNT = 4096
LOG = "practice.jsonl.gz"
PITCHES = (18, 21, 24, 27)


def arrays():
    r = ink.s.read("ink", s.INK)
    d = ink.previous.read("material", ink.s.MATERIAL)
    body = np.fromfile(
        ink.previous.file(d, ink.m.CODES), "<u2", count=COUNT * 24
    ).reshape(COUNT, 24)
    index = np.fromfile(ink.s.file(r, ink.TRAIN), "<i4", count=COUNT * 24).reshape(
        COUNT, 24
    )
    atlas = np.memmap(
        ink.s.file(r, ink.ATLAS), "u1", "r", shape=(r["forms"], ink.SIDE, ink.SIDE)
    )
    desc = np.load(ink.s.file(r, ink.TRACE), allow_pickle=False)
    known = np.concatenate((np.arange(ink.grid.SIZE), desc[:, 1]))
    np.testing.assert_array_equal(known[index], body)
    assert (
        d["samples"]["actual"] >= COUNT
        and body.min() > 0
        and body.max() < ink.grid.SIZE
    )
    return body, index, atlas


def sheet(atlas, index):
    row, space, margin = 40, 24, 12
    assert index.shape == (16, space)
    height = row * len(index)
    width = max(PITCHES) * space + 2 * margin
    pic = np.full((height, width), 255, np.uint8)
    points = []
    for j, indices in enumerate(index):
        h = PITCHES[j % 4]
        top = row * j + (row - h) // 2
        for col, k in enumerate(indices):
            x = margin + col * h
            pic[top : top + h, x : x + h] = 255 - cv2.resize(
                atlas[k], (h, h), interpolation=cv2.INTER_AREA
            )
            points.append((x + h / 2, top + h / 2))
    return Image.fromarray(pic), np.asarray(points).T


def match(cuts, points, codes, hole):
    xs, ys = points
    seen = set()
    for k, (a, b, x, y, *_) in enumerate(cuts):
        z = np.flatnonzero((a <= xs) & (xs < x) & (b <= ys) & (ys < y))
        if len(z) != 1:
            continue
        j = int(z[0])
        if j in seen or codes[j] < gl.EXT or codes[j] == hole:
            continue
        seen.add(j)
        yield k, j, int(codes[j])


def optimal(mistakes):
    return min(gl.STEPS, key=lambda i: (mistakes[i], i))


def one(field, positions, check):
    events = []
    for k, j, truth in positions:
        labels = [int(field.codes[k])] * len(gl.STEPS)
        if k in field.faces:
            seat = field.seats[k]
            labels = [gl.EXT + seat.add(field.faces[k], step) for step in gl.STEPS]
            if check:
                full = [
                    gl.EXT + seat.add(field.faces[k], step, full=True)
                    for step in gl.STEPS
                ]
                assert full == labels
        events.append([k, j, truth, k in field.faces, *labels])
    return events


@torch.inference_mode()
def main(plan):
    assert plan == s.PLAN
    t, b = s.start(
        "fit",
        s.R / "fit.py",
        ink.s.R / "ink.py",
        ink.s.R / "study.py",
        "research/paired_type/material.py",
        c.check(ink.s.path("ink"), s.INK),
        c.check(ink.previous.path("material"), ink.s.MATERIAL),
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start = perf_counter()
    body, index, atlas = arrays()
    model = s.restore()
    seconds = perf_counter() - start
    marks = Counter()
    stats = Counter()
    errors = np.zeros((2, len(gl.STEPS)), np.int64)

    def run():
        for i in range(0, COUNT, 16):
            pic, points = sheet(atlas, index[i : i + 16])
            limits = body[i : i + 16].reshape(-1)
            try:
                field = model.prepare(pic, stats)
            except ValueError as exc:
                marks["unreadable"] += 16
                yield dict(offset=i, error=str(exc))
                continue
            positions = match(field.cuts, points, limits, model.hole)
            events = one(field, positions, True)
            for _, j, target, observed, *pred in events:
                fold = int(j >= 12 * 24)
                marks["check" if fold else "fit"] += 1
                if observed:
                    marks["checked_looks"] += 1
                errors[fold] += np.asarray(pred) != target
            marks["cuts"] += len(field.cuts)
            yield dict(offset=i, picture=c.digest(pic.tobytes()), readings=events)
            if (i + 16) % 256 == 0:
                print(
                    i + 16,
                    marks["fit"],
                    marks["check"],
                    round(perf_counter() - start, 2),
                    flush=True,
                )

    raw = c.rows(s.W / LOG, run())
    assert marks["fit"] > 0 and marks["check"] > 0
    selected = optimal(errors[0])
    check = np.zeros_like(errors)
    for rec in c.consume(s.W / LOG, raw):
        for _, j, target, _, *pred in rec.get("readings", []):
            for k, reading in enumerate(pred):
                check[int(j // 24 >= 12), k] += int(target != reading)
    np.testing.assert_array_equal(errors, check)
    card = dict(
        step=selected,
        denominator=8,
        graph=s.prior.GRAPH,
        dense=s.DENSE,
        brush=s.BRUSH,
        ink=s.INK,
    )
    pin = c.save(s.W / s.STRENGTH, card)
    s.save(
        "fit",
        t,
        b,
        files={LOG: raw, s.STRENGTH: pin},
        selected=selected,
        denominator=8,
        errors=errors.tolist(),
        marks=dict(marks),
        search=dict(stats),
        full_checks=marks["checked_looks"] * len(gl.STEPS),
        seconds=perf_counter() - start,
        load=seconds,
        forms=len(model.glass.addresses),
        brush_parameters=sum(p.numel() for p in model.glass.net.parameters()),
        dense_parameters=sum(p.numel() for p in model.strong.parameters()),
        camera_parameters=sum(p.numel() for p in model.camera.network.parameters()),
        pitches=list(PITCHES),
        lines=COUNT,
        characters=int(body.size),
        train_lines=COUNT * 3 // 4,
        check_lines=COUNT // 4,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
