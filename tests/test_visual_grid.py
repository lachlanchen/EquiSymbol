import numpy as np
import pytest
from equisymbol import visual_grid as g
from research.paired_type import material as m


def test_complete_partition_even_with_image_ties():
    v = np.ones((32, 14))
    assert g.partition(v, 5).tolist() == [
        4 * ((i >> 4) * 4 + ((i >> 2) & 1) * 2 + (i & 1))
        + ((i >> 3) & 1) * 2
        + ((i >> 1) & 1)
        for i in range(32)
    ]
    data = np.random.default_rng(17).integers(0, 1021, (8192, 19))
    view = g.partition(data, 13)
    assert sorted(view.tolist()) == list(range(8192))
    with pytest.raises(ValueError):
        g.partition(data, 12)


def test_real_ink_and_native_cells():
    maps = [m.cmap(i) for i in range(len(m.FACES))]
    for face in range(5):
        pic, count = m.paint("山川 a sentence", maps, face, 21, 0.0)
        assert count >= 0 and pic.any()
        source, opts = m.augment(pic, np.random.default_rng(3))
        assert source.shape == (32, 768) and opts["ink"] <= 752
    for c in ("山", "文", "今"):
        assert g.lexicon().known(g.lexicon().alphabet.spelling.cell(c)) == c
    assert m.paint(chr(0x10FFFC), maps, 1, 18, 0.0) == (None, "font")


def test_exact_orders_and_minimum_exposure():
    stream = m.permutations(list(range(11)), np.random.default_rng(1))
    for _ in range(4):
        assert sorted(next(stream) for _ in range(11)) == list(range(11))
    assert (m.N - m.REAL) * m.LENGTH // (g.N - 1) == 96
