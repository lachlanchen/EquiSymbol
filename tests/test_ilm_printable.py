"""The compressed reader has no implementation of an unrestricted spelling head."""

from itertools import product
import pytest

from equisymbol import printable as compact
from equisymbol import spell
from equisymbol.lessons import print_answer, concatenate, quote_answer


def test_code():
    for r in ((), (2, 3), (2, 2, 3, 4, 2), (17, 33)):
        codes = set()
        for choice in product(*(range(n) for n in r)):
            raw = compact.encode(r, choice)
            assert compact.decode(r, raw) == choice
            codes.add(int.from_bytes(raw, "little"))
        assert codes == set(range(len(codes)))
    with pytest.raises(ValueError):
        compact.decode((2, 3), b"\x06")
    with pytest.raises(ValueError):
        compact.decode((), b"\0")
    with pytest.raises(ValueError):
        compact.encode((1, 2), (0, 1))
    with pytest.raises(ValueError):
        compact.encode((2,), (-1,))
    with pytest.raises(ValueError):
        compact.encode((2,), ())


def test_read_in_isolation(monkeypatch):
    groups = compact.alternatives()
    alphabet = tuple(map(len, groups.values()))
    assert compact.size(alphabet) == 28
    data = (compact.ROOT / compact.CHOICES).read_bytes()
    codes = compact.decode(alphabet, data)
    assert compact.encode(alphabet, codes) == data
    cells = print_answer("".join(v[-1] for v in groups.values()))
    h = concatenate(cells, quote_answer(cells.visual, 0, 2))
    main = spell.Speller().read(h, copies=False)
    activated = []
    old = compact._get

    def checked(k):
        if k == "spell/readings.bin":
            raise AssertionError("unrestricted reading was requested")
        activated.append(k)
        return old(k)

    monkeypatch.setattr(compact, "_get", checked)
    monkeypatch.setattr(spell, "_get", checked)
    short = compact.Printable().read(h, copies=False)
    assert sorted(activated) == ["lessons/aliases.json", "pen/paint.u8", "pen/unambiguous.i32"]
    assert main.text() == short.text()
    assert all(cell.unique is None for cell in short.cells)
    assert all(cell.learned is None for cell in short.cells)
    assert short.text()[-2:] == "\ufffc\ufffc"
    assert [c.candidates for c in short.cells] == [c.candidates for c in main.cells]
