"""Check cuts on original marks without recomputing an answer."""

from pathlib import Path
from hashlib import sha256
import pytest

from equisymbol.field_studio.batch import compose, Invalid
from equisymbol.paired_stream import PairedStrip

ROOT = Path("evidence/stream-v1").resolve()


def test_pixel_selection(tmp_path):
    path = ROOT / "single-writer/examples/notice0-picture-source.eqr"
    drawing = ROOT / "glyph-studio/trial/en-0-answer-0.eqr"
    source = PairedStrip.loads(path.read_bytes())
    extra = PairedStrip.loads(drawing.read_bytes())
    assert len(extra) == 1 and source.original != source.reading
    parts = [
        dict(reply=1, take=[0, 3]),
        dict(file=drawing.relative_to(ROOT).as_posix(), take=[0, 1]),
        dict(reply=1, take=[6, 9]),
    ]
    output = PairedStrip.loads(
        compose(parts, ROOT, {1: (path, sha256(path.read_bytes()).hexdigest())})
    )
    for layer in ("original", "reading"):
        src = getattr(source, layer)
        assert (
            getattr(output, layer).cells
            == src.cells[:3] + getattr(extra, layer).cells + src.cells[6:9]
        )
    assert output.select(3, 4) == extra


@pytest.mark.parametrize(
    "parts",
    [
        [],
        [{"file": "a.txt", "take": [0, 1]}],
        [{"parts": [], "take": [1, 2]}],
        [{"reply": 1, "take": [False, 1]}],
        [{"reply": 1, "take": [2, 2]}],
        [{"file": "a.txt", "take": [-2, 1]}],
        [{"reply": 1, "file": "a.txt", "take": [0, 1]}],
        [None] * 33,
    ],
)
def test_no_implicit_marks(parts, tmp_path):
    (tmp_path / "a.txt").write_bytes(b"example")
    with pytest.raises(Invalid):
        compose(parts, tmp_path, {})
