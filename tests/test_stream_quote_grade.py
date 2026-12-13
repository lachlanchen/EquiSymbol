import pytest
from research.grade_stream_quotation import score, outcomes, close
from research.emit_stream_quotation import CONDITIONS, NATIVE, MODES
from radial.stream_folio import Folio, Glyph


def sample(c):
    return Folio((Glyph(1, 1, bytes([c, 0, 9, 0])),))


def test_mixed_carrier():
    x = sample(3)
    assert score(("HELLO", x, "complete"), x, "Hello", False)["exact"]
    assert not score(("HELLO", x, "complete"), x, "Hello", False)["bytes"]
    assert not score(("HELLO", x, "cap"), x, "HELLO", False)["exact"]
    assert score((None, x, "complete"), x, "unused", True)["exact"]
    assert not score((None, x, "complete"), sample(4), "unused", True)["exact"]
    assert not score((None, None, "absent"), x, "unused", False)["exact"]
    with pytest.raises(AssertionError):
        close("")


def test_double():
    x = sample(9)

    def one(i, j):
        cases = {}
        for v in CONDITIONS:
            cases[v] = {}
            for k in (*MODES, *(("native",) if v in NATIVE else ())):
                ok = v != "donor" and (k == "match" or j == 0)
                cases[v][k] = score(
                    ("A", x, "complete") if ok else (None, None, "absent"), x, "A", False
                )
        return dict(
            family=i,
            group="a",
            scores=cases,
            asked=True,
            used=True,
            page=True,
            cost={},
            language=("en", "zh")[j],
        )

    h = outcomes([[one(i, j) for j in (0, 1)] for i in range(8)], "match")
    assert h["decision"]["deploy"] and h["decision"]["visual_match"]
    assert h["summary"]["conditions"]["automatic"]["native"]["all"]["exact"] == 8
    assert h["summary"]["conditions"]["automatic"]["native"]["both"]["exact"] == 0
    assert h["paired"]["exact"]["match"]["supplied"]["interval"] == [1.0, 1.0]
