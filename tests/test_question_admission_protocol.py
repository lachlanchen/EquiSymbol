from types import SimpleNamespace
from copy import deepcopy

import numpy as np
import torch
import pytest
from radial.stream_folio import Folio, Glyph
from radial.stream_glance_reader import Reader
from radial.stream_question_innovation import Admission
from research import grade_stream_question_innovation as grade
from research.stream_exam_kit import load_rows

audit = grade.audit
run = audit.run


def fixture(p, full=False):
    # Emulate the full camera's extra channels; check every shared and erased feature.
    if not full:
        return p

    def observe(pairs):
        data = p.observe(pairs)
        return SimpleNamespace(page=data.page, bank=torch.nn.functional.pad(data.bank, (128, 0)))

    def layer(page, bank):
        return p.layer(page, bank[:, 128:])

    return SimpleNamespace(observe=observe, layer=layer)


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
    model = Reader(Admission("ridge").eval().requires_grad_(False))
    nets = {k: fixture(model, k == "pages") for k in run.ARMS}
    req = [("test", "en", 13, q, p)]
    report = run.collect(tmp_path, nets, req, n=1, noisy=False)
    path = tmp_path / "answers.gz"
    items = list(load_rows(path, report["files"][path.name]))

    def records():
        return [({k: v for k, v in r.items() if k != "arms"}, q, p) for r in items]

    stats = audit.check(items, records(), tmp_path, report)
    assert stats["long_views"] == 2 and stats["answers"] == 10
    assert stats["max_error"] < 1e-10
    truth = items[0]["arms"]["ridge"]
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
    grades = list(grade.assess(items, labels))
    assert grades[0]["intact"]["ridge"]["exact"]
    assert grade.summarize(grades, 128)["comparisons"]["scalar"]["interval"] == [0, 0]
    bad = deepcopy(items)
    bad[0]["arms"]["scalar"]["left"] += 1
    with pytest.raises(AssertionError):
        audit.check(bad, records(), tmp_path, report)
    bad = deepcopy(items)
    bad[-1]["arms"]["more"]["logits"][-1]["sha"] = "x"
    with pytest.raises(AssertionError):
        audit.check(bad, records(), tmp_path, report)


def test_article_weights():
    def question(article, ok):
        sides = {k: dict(exact=(ok if k == "ridge" else not ok)) for k in run.ARMS}
        return dict(article=article, long=False, legal=True, intact=sides, erased=sides)

    more = [question("long", False)] * 9 + [question("other", True)]
    report = grade.summarize(more, 256)
    assert report["articles"] == 2 and report["questions"] == 10
    assert report["by_article"]["ridge"] == 0.5
    for k in ("scalar", "more", "pages", "substitute"):
        assert report["comparisons"][k] == dict(gained=1, lost=9, difference=0.0, interval=[-1.0, 1.0])
    assert report["comparisons"]["erased"]["interval"] == [0, 0]


def test_one_loop_and_six_timing_sweeps():
    from research import time_stream_question_innovation as time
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

    models = {a: Test() for a in run.ARMS}
    xs = [
        (
            i,
            "en" if i < 32 else "zh",
            question,
            page,
            {name: question.fingerprint if name == "pages" else None for name in run.ARMS},
        )
        for i in range(64)
    ]
    times, order, flat = time.time_panels(models, xs, torch.device("cpu"))
    assert len(flat) == 64 * 5 * 6 and len(order) == 5 * 6
    assert times["pages/plain"]["primary_image_matches"] == 64
    assert times["ridge/plain"]["warmup_self_matches"] == 64
