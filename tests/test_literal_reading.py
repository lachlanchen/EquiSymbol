"""Regression for the blank as a scored prediction."""

from types import SimpleNamespace
from io import BytesIO
from zipfile import ZipFile
import pytest
from equisymbol.document_eye import earlier as ink, literal_reading as raw
from research.early_forms import write, check


@pytest.mark.parametrize("winner", [" ", "日"])
def test_reading_round_trip(winner):
    image = raw.mark("木")
    choices = [dict(text=winner, probability=0.6), dict(text="水", probability=0.4)]
    assert (
        raw.mark(winner)
        == ink.lexicon().alphabet.spelling.render(winner.encode()).strip_labels()
    )
    synthetic = SimpleNamespace(predict=lambda _: (image, choices))
    response = raw.Reader.read(synthetic, b"")
    assert response.record["status"] == ("blank" if winner == " " else "suggestion")
    if winner.strip():
        assert response == ink.Reader.read(synthetic, b"")
    with ZipFile(BytesIO(), "w") as z:
        row = write.answer(choices, z, set())
        assert row["answer"] == response.record["answer"]
        assert check.correct(row, z, {}) == [winner, "水"]


@pytest.mark.parametrize("bad", ["", "  ", None])
def test_single_cell(bad):
    with pytest.raises(ValueError):
        raw.mark(bad)
