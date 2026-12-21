import numpy as np
import torch
from research.idiom_paths import lens, measure
from equisymbol.visual_dialogue import idiom_paths as p


def test_group_boundaries_and_shift():
    rng = np.random.default_rng(300)
    sizes = np.array([1, 10, 2, 7])
    terms = rng.normal(size=(24, 10, 4, 4))
    full = lens.relations(terms, sizes)
    decisions = lens.choose(full, sizes)
    for j, sl in lens.parts(sizes):
        independent = p.policies(
            torch.from_numpy(terms[sl]), torch.from_numpy(terms[[20 + j]])
        ).numpy()
        assert np.array_equal(independent, full[sl])
        for k in range(10):
            assert len(set(decisions[sl, k, 1])) == sizes[j]
    assert decisions.shape == (20, 10, 2)
    assert measure.difference(terms[:, :, :2], terms, sizes)["changed"] == 0
    bad = terms[:, :, :2].copy()
    bad[22, 1, 0, 2] -= 0.2
    with np.testing.assert_raises(ValueError):
        measure.difference(bad, terms, sizes)


def test_shortcut_layout_uses_identical_isolated_options():
    sizes = np.array([2, 1])
    x = np.zeros((2, 3, 64), dtype=np.int64)
    x[0, :, 0] = 100
    y = np.arange(160).reshape(2, 2, 10, 4)
    fields, bank = lens.layouts(dict(x=x, y=y, sizes=sizes), 0)
    assert fields.shape == (5, 64) and (fields[-2:, :30] == 8192).all()
    assert (fields[:3, 0] == 100).all() and not fields[:, 30:34].any()
    assert np.array_equal(bank, y[0, [0, 0, 1, 0, 1]])
    equal = np.zeros((3, 10, 10))
    answers = lens.choose(equal, sizes)
    assert (answers[:, :, 0] == 0).all() and set(answers[:2, 0, 1]) == {0, 1}
    answer_keys = np.arange(20).reshape(2, 10)
    selected = lens.choices(
        answers, dict(sizes=sizes, address_sans=answer_keys), "sans"
    )
    assert (selected[:2, :, 0] == 0).all() and (selected[2] == 10).all()
