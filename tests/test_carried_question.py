from collections import Counter
from types import SimpleNamespace as Row

import pytest

from equisymbol.carried_question import ask, extend, marks, packet
from radial.stream_folio import Folio, Glyph
from research.carried_answer.freeze import splice


def test_real_packet_has_unnamed_carry_and_question():
    a = Folio((Glyph(1, 2, b"\x80\x02\x01\xff\xb0\x04\xad\xff"),))
    b = Folio((Glyph(2, 1, b"\x08\x12\x41\xff\x60\x54\xfd\xff"),))
    calls = []

    def read(page, q):
        calls.append((page, q))
        return Row(answer=Row(ink=a)), Row(question=b), None

    # Test double returns a different question reading than the original.
    _, link, _ = ask(Row(read=read), "one", "C", "two")
    assert calls == [("one", "C"), ("two", link.packet)]
    target = Folio(a.cells + marks(" ").cells + b.cells)
    assert marks(link.packet) == target
    assert (link.start, link.stop, link.length) == (0, 1, 3)
    ledger = {"orig": b, "transfer": a, "w": target}

    def require(k, v):
        assert ledger[k] == v

    ink = Row(count=Counter(), ink=ledger.get, same=require)
    ok = dict(size=3, interval=[0, 1], submitted="w", prompt="w")
    splice(ink, "transfer", ok, "orig")
    with pytest.raises(AssertionError):
        splice(ink, "transfer", ok, "transfer")
    with pytest.raises(AssertionError):
        splice(ink, "transfer", dict(ok, interval=[1, 2]), "orig")


def test_missing_and_cap():
    calls = []

    def read(page, q):
        calls.append((page, q))
        return Row(answer=None), Row(question=marks("which")), None

    fst, k, last = ask(Row(read=read), 1, "example", 2)
    assert k is last is None and len(calls) == 1
    with pytest.raises(ValueError):
        extend(marks("a"), marks(""))
    with pytest.raises(ValueError):
        extend(marks(""), marks("b"))
    assert extend(packet(marks("k" * 96)), marks("?" * 159)).length == 256
    with pytest.raises(ValueError):
        extend(marks("k" * 96), marks("?" * 160))
    with pytest.raises(TypeError):
        extend("x", marks("b"))
