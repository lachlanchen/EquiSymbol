"""The independent interval sweep is equivalent to enumerating all pairs of edges."""

from __future__ import annotations

from base64 import b64encode
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from radial.stream_edges import Edges
from radial.stream_folio import Glyph, Folio
from radial.stream_selection_base import lexicon
from radial.stream_visual_answer import output
from research.check_stream_paper_answers import inspect, parse, Sweep, ranges, compare
from research.grade_stream_paper_questions import estimate, one
from research.prepare_stream_paper_questions import editions, digest
from research.stream_letter_coverage import Ink


def test_overlaps_and_all_bounds():
    random = np.random.default_rng(983)
    for u in range(100):
        w, h = 11, 9
        t = u % 4
        m, n = (w, h) if t % 2 == 0 else (h, w)
        loc = random.integers(w * h, size=50)
        who = random.integers(0, 6, size=50)
        who[:6] = range(6)
        boxes = []
        for j in range(8):
            x = random.integers(m)
            y = random.integers(n)
            box = (x, y, random.integers(x + 1, m + 1), random.integers(y + 1, n + 1))
            boxes.append([box if j != 1 else None])
        skew = u % 3 * 0.91
        slow = Sweep(loc, who, (h, w), boxes, 6, t, skew)
        r = dict(layout=boxes, angle=t, deskew=skew, plane=(m, n), reading="?" * 8)
        fast = Ink(loc, who, (h, w), r, 6)
        for a, b in ((0, 1), (0, 6), (3, 6)):
            target = fast.target(a, b)
            for strict in (True, False):
                levels = slow.intervals([(a, b)], strict)
                possible = slow.possible(levels)
                verified = False
                for i in range(8):
                    for j in range(i + 1, 9):
                        ok = slow.covers([i, j], levels)
                        assert fast.mark(fast.count(i, j), target, strict) == ok
                        verified |= ok
                assert possible == verified == (fast.possible(target, strict) is not None)


def test_offline_wire_and_overlap():
    assert ranges("qaaaa", ["aa", "aaa", "aaa"]) == [(1, 3), (1, 4), (2, 4), (2, 5), (3, 5)]
    for j, length in ((0, 1), (1023, 1), (533, 80), (87, 96)):
        msg = Edges(j, length).pack()
        assert parse(msg) == [j, j + length]
        damaged = bytearray(msg)
        damaged[72] ^= 1
        with pytest.raises(AssertionError):
            parse(damaged)
    with pytest.raises(AssertionError):
        parse(Edges(0, 97).pack())


def test_true_rgba_reply():
    _, joint = lexicon()
    im = np.full((8, 12), 255, dtype=np.uint8)
    im[1:4, 1:4] = 0
    im[2:6, 7:11] = 60
    cuts = [(0, 0, 6, 8), (6, 0, 12, 8)]
    doc = dict(index=7, language="en", family="f", length=2, context="xy", track="new")
    labels = dict(index=7, labels=[["x"], ["y"]])
    cells = Folio(tuple(Glyph.from_image(Image.fromarray(im).crop(box)) for box in cuts))
    blob, _ = editions(im)
    geom = {
        "shape": im.shape,
        "position": np.flatnonzero(im < 255),
        "owner": (np.flatnonzero(im < 255) % 12 >= 6).astype(int),
    }
    page = dict(
        id=7,
        source="cuts",
        source_fp=cells.fingerprint,
        reading="xy",
        plane=[12, 8],
        angle=0,
        deskew=0.0,
        layout=[(z, "ink", 1, c, 0.2) for z, c in zip(cuts, "xy")],
        questions=[{}, {}],
        edition="clean",
    )
    store = {"cuts": cells.cells}
    for k in (0, 1):
        for name in ("original", "reading", "dual"):
            j = k if name == "dual" else int(name == "original" and k == 0)
            value = output(joint, cells, j * 96, 0.2, 0.1, "paper-" + name)
            store[digest(value.packet)] = value.visual.cells
            page["questions"][k][name] = dict(
                reply=value.receipt(), code=b64encode(value.edges).decode()
            )
    valid = Counter()
    p, answers = inspect(page, doc, labels, blob, geom, store.__getitem__, valid)
    assert valid["replies"] == 6 and valid["anonymous"] == 6
    xx = Ink(*[geom[k] for k in ("position", "owner", "shape")], page, 2)
    for j, z in enumerate(answers):
        truth = one(page, labels, doc, xx, j)
        for d in truth["methods"].values():
            d["bounds"] = list(d["bounds"])
        assert truth == z
    assert compare([p], answers) == estimate(answers, [p])
    store["cuts"] = tuple(reversed(store["cuts"]))
    with pytest.raises(AssertionError):
        inspect(page, doc, labels, blob, geom, store.__getitem__, valid)


def test_bootstrap_varies():
    g = np.random.default_rng(392)
    qs = []
    ps = []
    for i in range(76):
        ps.append(dict(id=i, edits=i, returned=11, characters=12, exact=False))
        for j in range(2):
            labels = {
                a: dict(
                    covered=g.random() < 0.55, strict=False, literal=False, anonymous=True, bounds=[0, 1]
                )
                for a in ["dual", "reading", "original"]
            }
            qs.append(dict(id=i, question=j, possible=True, strict=True, methods=labels))
    assert compare(ps, qs) == estimate(qs, ps)
