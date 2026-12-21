import numpy as np
import pytest
from research.idiom_paths import lens, seal, assess, recount


def test_frozen_packet_replayed_and_broken_addresses_fail():
    sizes = np.array([3, 3, 1])
    terms = np.random.default_rng(77).normal(size=(10, 10, 4, 4))
    scores = lens.relations(terms, sizes)
    answers = lens.choose(scores, sizes)
    table = np.array(
        [[str(i * 10 + j).encode() for j in range(10)] for i in range(3)], dtype="S64"
    )
    sheet = dict(sizes=sizes, address_serif=table)
    pictures = lens.choices(answers, sheet, "serif")
    data = dict(terms=terms, scores=scores, answers=answers, pictures=pictures)
    report = seal.check(data, sheet, "serif")
    assert report["max_drift"] < 1e-12 and report["replies"] == 140
    pictures[-1, 0, 0] = b"X"
    with pytest.raises(ValueError):
        seal.check(data, sheet, "serif")
    terms[0, 1, 0, 2] += 0.1
    with pytest.raises(ValueError):
        seal.check(data, sheet, "serif")


def test_key_order_missing_duplicate_out_of_range():
    assert assess.decode(b"k1,9\nk0,2\n", ["k0", "k1"]).tolist() == [2, 9]
    for bad in (b"k1,9\n", b"k1,1\nk1,2\n", b"k0,10\nk1,8\n"):
        with pytest.raises(ValueError):
            assess.decode(bad, ["k0", "k1"])


def test_screen_and_weighted_bootstrap():
    sizes = np.array([2, 1, 4, 5, 7])
    good = np.array([1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    y = np.arange(len(good))
    changed = y + (1 - good)
    train = np.zeros((19, 10), bool)
    train[7, 3] = 1
    selected, hist = recount.independent_counts(sizes, train, y, {"x": changed})
    assert selected.tolist() == [True, True, True, False, True]
    assert hist["x"].tolist() == [2, 0, 1, 2, 0]
    assert assess.distribute(sizes, good) == dict(
        blanks=19, exact=5, groups=5, complete=1
    )
    bootstrap = assess.limits(
        sizes, np.column_stack([hist["x"], hist["x"] - sizes]), 1200444
    )
    assert bootstrap[0][0] == 5 / 19
    assert np.array_equal(
        bootstrap, recount.infer(sizes, [hist["x"], hist["x"] - sizes], 1200444)
    )
