from types import SimpleNamespace
from copy import deepcopy

import numpy as np
import torch
import pytest
from radial.stream_folio import Folio, Glyph
from radial.stream_glance_reader import Reader
from radial.stream_anchor_field import Anchored
from research import grade_stream_anchors as grade
from research.stream_exam_kit import load_rows

audit = grade.audit
run = audit.run


def example():
    rng = np.random.default_rng(421)
    glyphs = tuple(Glyph(17, 13, rng.bytes(17 * 13 * 4)) for _ in range(11))
    q = Folio(glyphs).strip_labels()
    p = Folio(glyphs * 95).strip_labels()
    return q, p


@torch.inference_mode()
def test_actual_boundary_and_tamper(tmp_path):
    q, p = example()
    torch.manual_seed(22)
    model = Reader(Anchored("ordered").eval().requires_grad_(False))
    nets = {k: model for k in run.ARMS}
    req = [("test", "en", 13, q, p)]
    report = run.collect(tmp_path, nets, req, n=1, noisy=False)
    path = tmp_path / "answers.gz"
    items = list(load_rows(path, report["files"][path.name]))

    def records():
        return [({k: v for k, v in r.items() if k != "arms"}, q, p) for r in items]

    stats = audit.check(items, records(), tmp_path, report)
    assert stats["long_views"] == 2 and stats["answers"] == 6
    assert stats["max_error"] < 1e-10
    truth = items[0]["arms"]["ordered"]
    labels = [
        (
            "test",
            "en",
            13,
            "title",
            q.fingerprint,
            p.fingerprint,
            [(truth["left"], truth["right"], truth["picture"])],
        )
    ]
    joined = deepcopy(items)
    for row in joined:
        row["arms"].update(more=row["arms"]["ordered"], pages=row["arms"]["ordered"])
    grades = list(grade.assess(joined, labels))
    assert grades[0]["intact"]["ordered"]["exact"]
    assert grade.summarize(grades, 128)["comparisons"]["unrestricted"]["interval"] == [0, 0]
    bad = deepcopy(items)
    bad[0]["arms"]["unrestricted"]["left"] += 1
    with pytest.raises(AssertionError):
        audit.check(bad, records(), tmp_path, report)
    bad = deepcopy(items)
    bad[-1]["arms"]["relaxed"]["logits"][-1]["sha"] = "x"
    with pytest.raises(AssertionError):
        audit.check(bad, records(), tmp_path, report)


def test_natural_name_and_assignment_switches(tmp_path):
    from research import read_anchor_examples as show

    torch.manual_seed(3)
    net = Reader(Anchored("ordered").eval().requires_grad_(False))
    report = show.compare({"reader": net}, tmp_path)
    assert len(report["cases"]) == 8 and len(report["scores"]) == 2
    for lang in ("en", "zh"):
        group = [r for r in report["cases"] if r["lang"] == lang]
        assert [r["page"][r["expected_left"]] for r in group] == list("水山山水")
        assert len({r["page_png"] for r in group}) == 2
        for r in group:
            a = r["arms"]["reader"]
            assert a["file"] in report["files"]
            assert a["display"] == r["page"][a["left"] : a["right"]]
            assert a["correct"] == (a["display"] == r["page"][r["expected_left"]])


def test_article_weights():
    def question(article, ok):
        sides = {k: dict(exact=(ok if k == "ordered" else not ok)) for k in run.ALL}
        return dict(article=article, long=False, legal=True, intact=sides, erased=sides)

    more = [question("long", False)] * 9 + [question("other", True)]
    report = grade.summarize(more, 256)
    assert report["articles"] == 2 and report["questions"] == 10
    assert report["by_article"]["ordered"] == 0.5
    for k in ("unrestricted", "more", "pages", "relaxed"):
        assert report["comparisons"][k] == dict(gained=1, lost=9, difference=0.0, interval=[-1.0, 1.0])
    assert report["comparisons"]["erased"]["interval"] == [0, 0]


def test_one_loop_and_six_timing_sweeps():
    from research import time_stream_anchors as time
    from radial.stream_folio import Folio, Glyph
    import torch

    rng = np.random.default_rng(23)
    cell = Glyph(2, 2, rng.bytes(16))
    question = Folio((cell,))
    page = Folio((cell, cell))
    edges = time.old.Edges

    class Test:
        @staticmethod
        def observe(batch, memory=None):
            return None

        @staticmethod
        def choose(batch, view):
            payload = edges(0, 1).pack()
            return [SimpleNamespace(left=0, edges=payload, visual=question)]

    models = {a: Test() for a in run.ALL}
    xs = [
        (
            i,
            "en" if i < 32 else "zh",
            question,
            page,
            {name: question.fingerprint if name == "pages" else None for name in run.ALL},
        )
        for i in range(64)
    ]
    times, order, flat = time.time_panels(models, xs, torch.device("cpu"))
    assert len(flat) == 64 * 5 * 6 and len(order) == 5 * 6
    assert times["pages/plain"]["primary_image_matches"] == 64
    assert times["ordered/plain"]["warmup_self_matches"] == 64
