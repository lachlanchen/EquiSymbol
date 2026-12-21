import pytest
import numpy as np
from PIL import Image, ImageDraw
from equisymbol.visual_dialogue import temporary_letters as m, letter_reader as lens
from equisymbol.visual_dialogue import ink_slots as slot, reading

pytest_plugins = ["test_shared_reader"]


def test_two_single_winners_are_wrong():
    z = [[5, 3, 1], [6, 0, 3], [8, 1, 0]]
    assert m.integrate(z, "single").winner == 0
    assert m.integrate(z, "cycle").scores() == (0, 3, 1)
    assert m.integrate(z, "all").scores() == (0, 3, 1)
    assert m.residual(z) == 0
    z[2][0] += 3
    assert m.residual(z) > 1


@pytest.mark.parametrize("n", range(1, 13))
def test_ring(n):
    rng = np.random.default_rng(1200427 + n)
    for _ in range(32):
        v = rng.integers(-5, 6, n)
        a = rng.integers(-5, 6, n)
        c = rng.integers(-5, 6, n)
        scores = np.stack([np.roll(v, j) + a + c[j] for j in range(n)])
        for k in ("cycle", "all"):
            r = m.integrate(scores, k)
            assert r.scores() == tuple(v - v[0])
            assert r.ties == tuple(np.flatnonzero(v == max(v)))
        if n > 2:
            assert m.residual(scores) == 0
        random = rng.integers(-50, 51, (n, n))
        clean = m.integrate(random)
        altered = m.integrate(random + a[None] + c[:, None])
        assert clean.scores() == altered.scores()
        if n <= 2:
            assert clean.scores() == m.integrate(random, "all").scores()
        else:
            residual = np.array(clean.scores()) - np.roll(clean.scores(), -1)
            d = np.roll(random[1] - random[0], -1)
            assert np.allclose(residual, d - d.mean(), rtol=0, atol=1e-12)


def test_binary():
    rows = [[1.0, 2**-110], [1.0, 0.0]]
    assert sum([1.0, 2**-110]) == 1
    assert m.integrate(rows).ties == (1,)
    assert m.integrate(rows, "all").winner == 1
    assert m.integrate([[1, 1], [0, 0]]).ties == (0, 1)
    assert m.integrate([]).winner is None
    for q in [[[1, 2]], [[1], [0]], [[float("inf")]], [[1, 2], [2]]]:
        with pytest.raises(ValueError):
            m.integrate(q)


def fake(swap):
    page = Image.new("RGB", (215, 40), "white")
    pen = ImageDraw.Draw(page)
    for x in [4, 84, 180]:
        pen.rectangle((x, 11, x + 8, 28), fill="black")
    shapes = []
    for j, x in enumerate([46, 131]):
        size = 11 if j == swap else 9
        box = (x - size, 20 - size, x + size + 1, 20 + size + 1)
        pen.ellipse(
            (*box[:2], box[2] - 1, box[3] - 1), fill="blue" if j == swap else "black"
        )
        shapes.append(slot.Slot(box, (6, 34), 2))
    return m.Page.from_sites(page, shapes)


def test_pixels():
    a, b = fake(0), fake(1)
    assert a.available.cells == tuple(reversed(b.available.cells))
    for page in [a, b]:
        _, centers = slot.frame(page.original, page.sites)
        assert centers == tuple(
            ((x + u) // 2, (y + v) // 2) for x, y, u, v in page.boxes
        )
        assert page.print(1).tobytes() != page.print(0).tobytes()
        for idx in [0, 1]:
            assert a.print(idx).tobytes() == b.print(idx).tobytes()
            row, c, x, _ = m.surface_record(
                page, m.integrate([[float(i == idx) for i in range(2)]], "single")
            )
            assert c.characters == (m.ALPHABET[idx],)
            assert x.ink.cells == (page.available.cells[idx],)
            assert row["opaque"] and row["stop"] == "complete"
            assert reading.opaque(x.payload) == x.ink
    original = a.original.copy()
    empty = m.Page.from_sites(original, ())
    assert m.surface_record(empty, m.integrate([]))[0]["stop"] == "abstain"


def test_empty_detection(loaded):
    r = lens.Reader(loaded)
    pg = Image.new("RGB", (340, 155), "white")
    p = r.find(pg)
    assert not p.sites
    meta, data = r.ask("Which?", page=pg).export()
    assert len(data) > 0 and meta["output"]["stop"] == "abstain"


def test_real_forward(loaded, tmp_path):
    reader = lens.Reader(loaded)
    first, second = [
        lens.Question.make(loaded, "Which block?", pic) for pic in (False, True)
    ]
    p = fake(0)
    shortened = reader.observe(p, [first, second])
    assert len(shortened) == 2
    for i, q in enumerate((first, second)):
        entry, e = shortened[i], reader.observe(p, [q], "all")[0]
        assert entry.scores == e.scores
        assert len(e.scores) == 2 and len(e.scores[0]) == 2
        assert (
            entry.export("cycle")[0]["output"]["eqg"]
            == e.export("all")[0]["output"]["eqg"]
        )
        meta = e.save(tmp_path / str(i))
        assert meta["question"] == ("typed", "picture")[i]
        assert "reading-1.png" in meta["files"]
