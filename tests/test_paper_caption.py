import pytest
from radial.stream_folio import Folio, Glyph
from equisymbol.paired_stream import PairedStrip
from research.paper_caption.read import correct, reversed_counts


def stripes(n, base):
    return Folio(tuple(Glyph(1, 1, bytes([base + i, 3, 6, 255])) for i in range(n)))


def test_move_both_views():
    text = "24 GPUs and 96 GPUs"
    n = len(text)
    p = PairedStrip(stripes(n, 0), stripes(n, 100))
    q = PairedStrip.loads(reversed_counts(p, text).eqr)
    assert q.select(2, 12) == p.select(2, 12)
    assert q.select(14, n) == p.select(14, n)
    assert q.select(0, 2) == p.select(12, 14)
    assert q.select(12, 14) == p.select(0, 2)
    with pytest.raises(AssertionError):
        reversed_counts(p, text + " 24 GPUs")


def test_score_reverses_with_content():
    assert correct("24 GPUs", 1, "text") and not correct("24 GPUs", 1, "counterfactual")
    assert not correct("96", 1, "image") and correct("96", 1, "counterfactual")
    assert not correct("96.0", 2, "typed_stream") and correct("24", 2, "counterfactual")
    assert correct("96 GPUs", 2, "picture_stream")
