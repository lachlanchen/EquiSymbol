"""Frozen calibration, matched sampling and pixel-assignment tests."""

from io import BytesIO
import cv2
import numpy as np
import zipfile
from PIL import Image
from radial.stream_entry_pixels import typeset, normalize
from radial.stream_entry_vision import Proposal, WordReader
from radial.stream_dictionary import Reader, Page, winner
from radial.stream_sign_readings import native
from research.grade_stream_entries import (
    quality,
    integral,
    amount,
    intersect,
    iou,
    threshold,
    measure,
    counts,
    intervals,
    controls,
    KEYS,
    BOOKS,
    FORMS,
    LIMIT,
)
from research.emit_stream_entries import row_picture


def example(j, correct, v=0.32, present=True, book=BOOKS[0], page=0):
    options = {
        key: dict(quality={"strict": int(correct)} if present else {}, score=v, choice=0) for key in KEYS
    }
    return dict(
        options=options, book=book, page=page, form=FORMS[j % 3], real=present, reachable=int(correct)
    )


def test_calibrated_at_boundary():
    yes = [example(i, True, 0.42) for i in range(20)]
    no = [example(i, False, 0.28, False) for i in range(20)]
    key = KEYS[0]
    no[0]["options"][key]["score"] = 0.42
    t = threshold(yes + no, key)
    assert t == 0.42
    score = measure(yes + no, key, t)
    assert score["strict"] == 20 and score["false"] == 1
    no[1]["options"][key]["score"] = t
    assert threshold(yes + no, key) == LIMIT


def test_bootstrap_page_and_per_book():
    cases = []
    for h, b in enumerate(BOOKS):
        for j in range(3 + h * 5):
            for i in range(9):
                a = example(i, True, book=b, page=j)
                a["options"]["pixels"]["score"] = 0.1 if h else 0.5
                cases.append(a)
                cases.append(example(i, False, 0.001, False, b, j))
    cutoffs = dict.fromkeys(KEYS, 0.2)
    ci = intervals(cases, cutoffs)
    m = counts(cases, cutoffs)
    assert controls(m, ci, "balanced")["usable"]
    assert ci["all"]["all"]["balanced/both minus pixels"]["interval"] == [8 / 11, 8 / 11]
    assert ci["jin-root"]["photo"]["free/both minus pixels"]["interval"] == [0.0, 0.0]


def test_tie_uses_strength_then_earlier():
    rows = [
        Proposal(s, (0.1, y, 0.17, y + 0.02), (0.22, y, 0.83, y + 0.05))
        for y, s in [(0.2, 0.75), (0.8, 0.8), (0.6, 0.8)]
    ]
    assert winner([0.8] * 3, rows) == 2
    page = Page(Image.new("RGBA", (800, 1280), "white"), tuple(rows), None)
    assert page.respond([0.2, 0.4, 0.3], 0.45).status == "unconfirmed"
    assert page.respond([0.2, 0.45, 0.3], 0.45).status == "cited"
    assert page.respond([0.4, 0.3, 0.5], 0.45).position == 2
    assert Page(page.source, (), None).respond([], 0.35).status == "no_rows"


def test_strip():
    m = np.zeros((80, 120), bool)
    m[12:40, 40:110] = True
    t = integral(m)
    a = (25, 10, 90, 40)
    b = (30, 25, 70, 65)
    assert amount(t, a) == 50 * 28
    assert amount(t, intersect(a, b)) == 30 * 15
    assert amount(t, intersect(a, (0, 0, 10, 1))) == 0
    assert np.isclose(iou(a, b), 600 / (65 * 30 + 40 * 40 - 600))
    canvas = Image.new("RGBA", (1000, 1000))
    targets = dict(rows=[dict(left=(0.1, 0.4, 0.2, 0.42), right=(0.25, 0.4, 0.9, 0.43))])
    assert not quality(
        targets, 0, [dict(proposal=dict(word=(0.1, 0.5, 0.2, 0.52)), box=(250, 400, 900, 430))], canvas
    )[0]["strict"]
    assert quality(
        targets, 0, [dict(proposal=dict(word=(0.1, 0.4, 0.2, 0.42)), box=(250, 400, 900, 430))], canvas
    )[0]["strict"]


def test_full_selection_without_spelling():
    cv2.setNumThreads(1)
    plane = Image.new("RGBA", (800, 1200), "white")
    plane.paste(typeset("sample"), (65, 101))
    plane.paste(typeset("page"), (220, 135))
    options = (Proposal(0.85, (0.08, 0.1, 0.25, 0.135), (0.28, 0.1, 0.85, 0.18)),)
    reader = Reader(None, WordReader("free").eval(), 0.0)
    page = reader.use(plane, options)
    assert not reader.scores(reader.use(plane, ()), [normalize(plane)])["free/both"][0]
    word = typeset("sample", separated=True)
    v = reader.ask(page, word)
    assert v.region.image().tobytes() == plane.crop(v.region.bounds).tobytes()
    folder = BytesIO()
    with zipfile.ZipFile(folder, "w") as z:
        items = row_picture(z, native(), plane, options, 0)
    assert items[0]["stream"] == v.region.cells.fingerprint
    with zipfile.ZipFile(folder) as z:
        assert len(z.namelist()) == 3
