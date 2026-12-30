"""Ink provenance and atomic export without a running reader."""

from types import SimpleNamespace
from time import perf_counter
import json
import pytest
import numpy as np
from equisymbol import list_page as app
from equisymbol.reading_session import _Fixed
from equisymbol.turn_reader import Answer
from equisymbol.list_reader import Result
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio


def glyphs(s):
    return Folio.typed(s, lexicon().alphabet.spelling.tiles).strip_labels()


def row(*, bad=None, empty=False):
    raw = glyphs("<top> DUNE")
    alt = glyphs("<top> DUNE")
    field = _Fixed(raw, alt)
    q = glyphs("which?")
    state = SimpleNamespace(
        observation=SimpleNamespace(original=field, question=q),
        prompt=len(q),
        page=len(field),
    )
    sizes = dict(parts=0 if empty else 2, mode=0 if empty else 1)
    policy = SimpleNamespace(sizes=sizes, mean=1.8, utility=(0.05, 0.51, 0.61))
    items = []
    if not empty:
        for left, right in [(6, 10), (0, 5)]:
            items.append(
                Answer(
                    glyphs("FAIL") if bad == "source" else field.stream(left, right),
                    glyphs("FAIL")
                    if bad == "answer"
                    else field.stream(left, right, proposed=True),
                    None,
                    left,
                    right,
                    [[2, 3, 4, 5]] if bad == "boxes" else None,
                    0.8,
                    None,
                )
            )
    return app.export(
        state, Result(policy, tuple(items)), ["text", "text"], perf_counter()
    )


def test_rank_and_display_order_and_reusable_cuts(tmp_path):
    result = row()
    assert [x["proposed"] for x in result.summary()] == ["<top>", "DUNE"]
    assert result.summary("mode") == result.summary()[-1:]
    root = tmp_path / "list"
    result.save(root)
    details = json.loads((root / "reading.json").read_text())
    assert details["decisions"] == dict(
        parts=["item-0002", "item-0001"], mode=["item-0001"]
    )
    assert details["items"]["item-0001"]["context"] == [0, 10]
    assert app.io.value(app.io.blob(root / "item-0001-source.eqg"), 256)[1] == glyphs(
        "DUNE"
    )
    text = (root / "index.html").read_text()
    assert (
        "<top>" not in text and "&lt;top&gt;" in text and text.count("<article>") == 3
    )
    with pytest.raises(FileExistsError):
        result.save(root)


@pytest.mark.parametrize("reason", ["source", "answer", "boxes"])
def test_bad_cut_never_exported(reason):
    with pytest.raises(ArithmeticError):
        row(bad=reason)


def test_empty_both_and_input_contract():
    result = row(empty=True)
    assert not result.summary() and not result.record["items"]
    assert app.view(result.record).count("No quotation selected") == 2
    assert app.io.value("A\nword", 6) == ("text", "A word")
    for bad in ("", "x" * 257, glyphs("too long"), [1, True], -1, [np.uint32(1)]):
        with pytest.raises(ValueError):
            app.io.value(bad, 4)
