from itertools import product
from pathlib import Path
import torch
import numpy as np
import pytest

from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.answer_ink import Reader, samples
from research.visible_answer import independent as ind, recount
from research.visible_answer.supervision import targets


def test_size_and_tied_interval_order():
    assert ind.exhaustive(np.zeros((3, 2))) == ((0, 1), pytest.approx(1 / 6))
    assert ind.exhaustive(np.empty((0, 2))) == (None, None)
    assert ind.exhaustive(np.array([[3, 0], [0, -9], [3, 4]]))[0] == (0, 3)


def test_mixed_spelling_rule():
    assert ind.rule("  A. 77!") == (2, 3)
    assert ind.rule("Answer: 77. Ending") == (8, 10)
    assert ind.rule("B99, minus −１３.６") == (11, 16)
    assert ind.rule("Z世") is None
    assert ind.rule(" There.") is None
    assert ind.rule("  ") is None
    assert ind.rule("㊿!") == (0, 1)


def test_standalone_numbers_and_letters():
    for left, right, truth in product(
        ["", "G: ", "1,", ".", " -", "\\n一"],
        ["", ",", "%", "t", "0", ".5", "+"],
        ["125", "1250", "5", "-125"],
    ):
        source = left + "１２５" + right
        assert ind.acceptable(source, False, truth) == set(targets(source, "en", truth))
    for line in ("A. not BA", "世A", "只A。", "A:A : B", " a, A", "A-A", "A&.7", " C "):
        assert ind.acceptable(line, True, "A") == set(targets(line, "science", "A"))
    assert not ind.grades("125", False, 12, {"visual": (0, 2)})["visual"]
    assert ind.grades("x = −５", False, -5, {"rule": (4, 6)})["rule"]


def test_newline_is_a_real_boundary():
    for before in ("11.\n", "2,\n"):
        t = before + "3. end"
        assert (
            ind.acceptable(t, False, 3)
            == {(len(before), len(before) + 1)}
            == set(targets(t, "en", 3))
        )
    assert not ind.acceptable("11.3", False, 3)


def test_measured_examples_and_numpy():
    mask = ind.Typeface()
    assert mask.cell("舊")[1] == "ink" and mask.cell("\n")[1] == "blank"
    assert mask.cell("\U0010ffff")[1] == "missing"
    for k in ("visual", "position"):
        m = ind.Weights(recount.FOLDER / (k + ".safetensors"), k == "position")
        reader = Reader.load(position_only=k == "position")
        for q in ("1", "2"):
            for n in ("typed", "altered-photo", "altered-choice"):
                png = (
                    Path("evidence/stream-v1/print-reading/single")
                    / q
                    / n
                    / "answer.eqg"
                )
                a = Carrier.receive(lexicon(), png.read_bytes()).ink
                s = reader(samples(a)[None], torch.ones(1, len(a), dtype=torch.bool))[
                    0
                ].numpy()
                independent = m(a)
                np.testing.assert_allclose(s, independent, rtol=1e-5, atol=3e-5)
                j, p = ind.exhaustive(independent)
                chosen = reader.select(a)
                assert (chosen.start, chosen.stop) == j
                assert chosen.mass == pytest.approx(p, abs=1e-5)


def test_cluster_and_bounds():
    folds = np.ones((112,), int)
    d = np.random.default_rng(1200407).integers(112, size=(10000, 112))
    v = recount.paired(folds, np.zeros_like(folds), d)
    assert v == dict(delta=1, wins=112, losses=0, ci=[1, 1])
    identity = recount.paired(folds, folds, d)
    assert identity["ci"] == [0, 0]
