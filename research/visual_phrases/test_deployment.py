"""Article pairing, cost boundaries and editable evidence on in-memory fixtures only."""

from hashlib import sha256
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from radial.stream_folio import Folio, Glyph
from equisymbol.phrases import Page, View, System
from equisymbol.reading_session import Layer, _Fixed
from . import grade, analysis, emit


def pair(i, j):
    return [
        dict(slot=n, exact=k, spelling=k, both_criteria=k, strict=k, reachable=True)
        for n, k in enumerate((i, j))
    ]


def example(key):
    out = {}
    for v in analysis.r.VIEWS:
        for name, (i, j) in dict(bound=(1, 1), permuted=(0, 1), interaction=(1, 0), qwen=(1, 1)).items():
            out[name + "-" + v] = pair(i, j)
            if name != "qwen":
                out[name + "-" + v + "-erased"] = pair(0, 0)
    out["qwen-question"] = pair(0, 0)
    return dict(key=key, scores=out)


def report(stats, board="same", ratio=101):
    models = dict(
        bound=dict(inventory=dict(total=21000000), energy=[]),
        permuted=dict(inventory=dict(total=21000000), energy=[]),
    )
    ref = dict(models={}, before=dict(boards=[dict(uuid="same")]))
    ours = dict(models=models, before=dict(boards=[dict(uuid=board)]))
    gen = dict(energy=[ref["before"]], parameters=dict(learned=2127532032))
    meter = {
        k + "-" + v: dict(
            calls=12,
            unchanged=12,
            full=dict(median_ms=90 if k == "qwen" else 1, median_seconds=ratio if k == "qwen" else 1),
        )
        for k in ("qwen", "bound")
        for v in analysis.r.VIEWS
    }
    return analysis.decision(stats, ours, ref, gen, meter)


def test_paired_sample():
    rows = [example(key) for key in analysis.r.NAMES for _ in range(3)]
    result = analysis.summarize(rows, repeats=100)
    d = report(result)
    assert d["matched_100x_pass"] and not d["matched_single_100x"]
    assert d["recommend"] and d["correspondence"]
    assert not report(result, "another")["matched_100x_pass"]
    assert not report(result, ratio=99.9)["matched_100x_pass"]
    # One unfavorable collection is sufficient to reject the proposed option.
    for item in rows[:3]:
        item["scores"]["bound-serif"] = pair(0, 0)
    result = analysis.summarize(rows, repeats=100)
    assert result["macro"]["bound-serif:exact"]["interval"] == [0.75, 0.75]
    assert not report(result)["recommend"] and not report(result)["matched_quality"]
    assert grade.analysis is analysis


def test_both_or_neither():
    row = example("fixture")
    row["scores"]["bound-sans"] = pair(0, 1)
    x = analysis.observations(row)
    assert x["bound-sans:exact"] == 0.5 and x["bound-sans:exact:pair"] == 0
    assert x["vs-permuted-bound-sans:exact:pair"] == 0
    assert emit.distribution([("aligned", 960, 513), ("erased", 530, 500)], "aligned")["extended"] == 1


def test_reversible():
    def glyph(tone):
        return Glyph.from_image(Image.new("L", (13, 21), tone))

    original = Folio((glyph(20), glyph(40)))
    edit = glyph(90)
    root = View(Layer(_Fixed(original, original)))
    first = Page(SimpleNamespace(), "marks", None, root)
    other = first.replace(1, edit)
    assert other.slice(0, 2, original=True) == original
    assert other.slice(1, 2).cells == (edit,)
    assert other.replace(1, None).slice(0, 2) == first.slice(0, 2)
    with pytest.raises(ValueError):
        first.replace(2, edit)


def test_require_whole_model(tmp_path):
    f = tmp_path / "model.json"
    f.write_text(json.dumps({"format": "incomplete"}))
    with pytest.raises(ValueError, match="Changed"):
        System.load(f, "0" * 64)
    with pytest.raises(ValueError, match="manifest"):
        System.load(f, sha256(f.read_bytes()).hexdigest())
