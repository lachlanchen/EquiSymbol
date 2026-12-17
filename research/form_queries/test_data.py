"""No corpus or fitted model is used by these checks."""

from PIL import Image
import numpy as np
import pytest

from .data import index, normalize
from equisymbol import form_ink as ink


def node(i, name, edges, region=(2, 4, 20, 25)):
    return dict(id=i, text=name, label="question" if name else "answer", box=list(region), linking=edges)


def test_bidirectional():
    # Repeated edges with different directions are a single link.
    a = node(1, "Case", [[1, 2]])
    b = node(2, None, [[1, 2], [2, 1]], (40, 31, 112, 37))
    cases, s, _ = index([b, a], 100, 80)
    assert s == {"used": 1} and cases[0]["box"] == [40, 31, 100, 37]
    a["linking"] = []
    assert index([a, b], 100, 80)[0] == cases
    c = node(3, None, [[1, 3]])
    assert index([a, b, c], 100, 80)[1] == {"multiple": 1}


def test_filter():
    assert normalize(" 姓　名") == normalize("姓名")
    a = node(1, "ＦieLd", [[1, 2]])
    b = node(2, None, [])
    c = node(3, "field ", [])
    assert index([a, b, c], 100, 80)[1] == {"repeated": 2}
    a["box"] = [12, 21, 33, 24]
    assert index([a, b], 30, 16)[1] == {"box": 1}


def test_exact_transfer():
    raw = np.random.default_rng(774).integers(256, size=(45, 128, 3), dtype=np.uint8)
    image = Image.fromarray(raw)
    answer = ink.quote(image, (2, 7, 43, 27))
    assert answer.cells[0].text is None
    assert answer.cells[0].suggested is None
    assert (np.array(ink.query(answer)) == raw[7:27, 2:43]).all()
    replay = ink.Folio.read(answer.framed(columns=1))
    assert replay.fingerprint == answer.fingerprint
    assert ink.query(replay).tobytes() == ink.query(answer).tobytes()
    for b in [(-1, 0, 1, 1), (5, 0, 7, 0), (20, 1, 129, 18)]:
        with pytest.raises(ValueError):
            ink.quote(image, b)


def test_fonts():
    for name in ["姓 名", "Début", "住所", "Número de trabajo"]:
        assert ink.query(ink.print_name(name)).tobytes() == ink.query(name).tobytes()
        assert ink.print_name(name, "sans") != ink.print_name(name, "serif")
