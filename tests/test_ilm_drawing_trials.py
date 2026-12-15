"""Model-independent tests on synthetic glyphs. No dictionary, corpus or trained weights."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from radial.stream_glance_reader import Reader, Selector
from radial.stream_folio import Glyph, Folio
from research import ilm_drawing_trials as trial, grade_ilm_interaction as exam
from research.stream_exam_kit import load_rows
from research.train_ilm_interaction import geometry


def test_actual_pixels_and_altered_scores(tmp_path):
    gen = np.random.default_rng(444)
    cells = [Glyph(17, 28, gen.bytes(17 * 28 * 4)) for i in range(15)]
    inputs = [
        (dict(index=i, sizes=[i + 3, 22]), Folio(tuple(cells[: i + 3])), Folio(tuple(cells[4:] * 2)))
        for i in range(3)
    ]
    names = ("small", "alternate")
    models = {
        name: Reader(Selector("shift").eval().requires_grad_(False), compiled=True) for name in names
    }
    manifest = trial.capture(models, tmp_path, inputs)

    def saved(key, release):
        return (
            SimpleNamespace(inputs=lambda pin: inputs),
            manifest,
            tmp_path,
            load_rows(tmp_path / "answers.jsonl.gz", manifest["files"]["answers.jsonl.gz"]),
        )

    obj = SimpleNamespace(saved=saved, PINS={"book": "source"}, ARMS=names)
    result = trial.check_ink(obj, "book", manifest)
    assert result["outputs"] == 6 and result["counts"]["legal"] == 6 * 22 * 23 // 2
    file = tmp_path / "alternate.logits"
    with file.open("r+b") as f:
        v = f.read(1)[0]
        f.seek(0)
        f.write(bytes([v ^ 1]))
    with pytest.raises(AssertionError):
        trial.check_ink(obj, "book", manifest)


def panel(erased=False):
    for group in range(24):
        for i in range(18):
            outcomes = {}
            for k in exam.ARMS:
                hit = i < 2 or (k == "interaction" and (i % 4 in (2, 3) or erased))
                outcomes[k] = dict(
                    left=i % 2, right=i % 2 + 1, **{m: int(hit) for m in trial.prior.METRICS}
                )
            yield dict(
                group=group,
                mode="original" if i < 2 else "four",
                blank=i >= 2 and i % 4 < 2,
                cluster=str(group // 2),
                slot=i % 2,
                scores=outcomes,
            )


def test_primary_endpoint_conditional_on_erasure():
    ok = exam.summarize(list(panel()), 98)
    assert ok["eligible"] and ok["clusters"] == 12 and ok["paired"]["detached"]["adjusted"]["lower"] == 1
    tied = exam.summarize(list(panel(True)), 98)
    assert not tied["eligible"] and tied["paired"]["detached"]["pictures"]["lower"] == 1
    assert tied["paired"]["detached"]["adjusted"]["upper"] == 0
    assert not exam.summarize(list(panel())[:18], 98)["qualified"]
    assert exam.summarize(list(panel())[:18], 98)["paired"]["whole"]["adjusted"]["lower"] is None
    ok["paired"]["detached"]["text"]["lower"] = -0.03
    assert not exam.meets(ok["paired"])


def test_invalid_names():
    for v in ((), ("bad name",), ("../path",), ("one", "one")):
        with pytest.raises(ValueError):
            trial.filenames(v)


def test_effective_dimension():
    assert geometry(torch.ones(4, 5))["effective_rank"] == 0
    assert geometry(torch.eye(5))["effective_rank"] == pytest.approx(4)
    assert geometry(torch.arange(6).reshape(3, 2))["effective_rank"] == pytest.approx(1.0)
