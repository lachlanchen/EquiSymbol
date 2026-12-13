"""Independent dense and sparse readings, including an empty stream."""

from itertools import product
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from radial.stream_folio import Folio
from radial.stream_manuscript import cut, PictureLine
from radial.stream_print_columns import Box
from research import grade_stream_manuscripts as g
from research import check_stream_manuscript_results as r
from research import stream_manuscript_order as m
from research import calibrate_stream_manuscript_detector as c


def test_all_graphs_agree_both_ways():
    for code in range(512):
        e = np.array([code >> j & 1 for j in range(9)], bool).reshape(3, 3)
        a, b = np.where(e[:, ::-1])
        edges = list(zip(a.tolist(), (2 - b).tolist()))
        assert r.grid(e) == (len(m.reading(edges)[0]), len(m.spatial(edges, 3, 3)))
    for h, w in [(0, 0), (17, 0), (0, 1)]:
        assert r.grid(np.zeros((h, w), bool)) == (0, 0)


def test_edit_distance_differs_from_box_error():
    truth = [
        dict(text=t, uncertain=(i == 1), bbox_px=[8 * i, 0, 7, 6])
        for i, t in enumerate(("天", "𢆥", ""))
    ]
    ref = "天𢆥"
    out = dict(text="天年字", marks=[dict(rect=[8 * i, 0, 8 * i + 7, 6]) for i in range(3)])
    x = g.grade(out, ref, truth, set(out["text"]))["counts"]
    assert x["ordered"] == x["spatial"] == 3 and x["all_correct"] == 1
    assert x["compound_or_absent"] == 1 and x["uncertain_ordered"] == 1
    assert x["supplementary_correct"] == 0 and x["oov"] == 1 and x["edits"] == 2
    empty = g.grade(dict(text="", marks=[]), ref, truth, set())["counts"]
    assert empty["ordered"] == 0 and empty["edits"] == 2 and empty["empties"] == 1
    for u, v in product(("文字", "𢆥", "Ｂ", "x", "  ", "𢆥" * 140 + "天", ""), repeat=2):
        assert g.Levenshtein.distance(u, v) == r.edits(u, v)
        assert g.normalized(u) == r.letters(u)


def test_views_and_optional_reading_keep_alpha_and_duplicate():
    raw = np.arange(9 * 9 * 4, dtype=np.uint8).reshape(9, 9, 4)
    im = Image.fromarray(raw)
    view = cut(im, [Box((0, 0, 2, 3), 0, 0.96), Box((6, 6, 8, 9), 0, 0.5), Box((0, 0, 2, 3), 1, 0.91)])
    assert view.glyphs.cells[0].rgba == view.glyphs.cells[2].rgba == raw[:3, :2].tobytes()

    class Guess:
        @staticmethod
        def read(f):
            return Folio(tuple(replace(x, suggested="甲") for x in f.cells))

    guess = view.suggest(Guess)
    assert guess.fingerprint == view.glyphs.fingerprint
    assert guess.project(suggestions=True) == "甲甲甲"
    assert view.glyphs.project(suggestions=True) == "\ufffc" * 3
    with pytest.raises(ValueError):
        PictureLine(guess, view.boxes)
    with pytest.raises(ValueError):
        cut(im, [Box((0, 0, 1, 1), 1, 0.8)])
    with pytest.raises(ValueError):
        cut(im, [Box((0, 0, 10, 1), 0, 0.8)])


def test_rank_prefers_simple_configuration_and_early_step_on_ties():
    records = [
        dict(
            settings=k,
            group=int(j == 24),
            counts=dict(labels=215 + int(j < 10), returned=177, ordered=86),
        )
        for k in product((0, *c.AT), c.SCALES, c.CUTOFF, c.MARGINS)
        for j in range(25)
    ]
    options = c.choose(records)["arms"]
    assert options["published"] == list(c.STOCK)
    assert options["adapted"] == [c.AT[0], 768, 83, 100]
    assert options["calibrated"] == [0, 768, 83, 100]
    assert options["weights"] == [c.AT[0], *c.STOCK[1:]]


def test_guard_conditions_include_both_comparators_and_standalone_pages():
    sample = dict(
        arms={"adapted": dict(macro={"ordered_f1": 0.84})},
        relative_to={
            k: dict(ordered_f1_gain=dict(mean=0.022, wins=3)) for k in ("published", "calibrated")
        },
    )
    report = dict(
        test=sample, reserved=dict(relative_to={"published": dict(cer_gain=dict(ci=[0, 0.03]))})
    )
    assert not g.verdict(report, True)["ordinary_vertical"]
    assert g.verdict(report, True)["manuscripts"]
    report["reserved"]["relative_to"]["published"]["cer_gain"]["ci"][0] = 0.00001
    assert g.verdict(report, True)["ordinary_vertical"]
    assert not g.verdict(report, False)["ordinary_vertical"]
    sample["relative_to"]["calibrated"]["ordered_f1_gain"]["wins"] = 2
    assert not g.verdict(report, True)["manuscripts"]
