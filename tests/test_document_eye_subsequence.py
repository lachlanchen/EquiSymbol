import itertools
import random

import pytest
from rapidfuzz.distance import LCSseq
from research.document_eye import subsequence as s


def exhaustive(cells, target):
    texts = [
        "".join(words) for words in itertools.product(*[["", *row] for row in cells])
    ]
    got = s.evaluate(cells, target)
    assert got["exact"] == (target in texts)
    assert got["common"] == max(
        LCSseq.similarity(target, candidate) for candidate in texts
    )
    assert got["relaxed"] >= got["exact"]
    witness = got["witness"]
    if witness is not None:
        assert witness == sorted(set(witness))
        assert any(
            "".join(w) == target
            for w in itertools.product(*[cells[i] for i in witness])
        )


def test_cannot_use_both_readings():
    assert not s.evaluate([["甲", "乙"]], "甲乙")["split_exact"]
    assert not s.evaluate([["甲乙", "丙丁"]], "甲丁")["split_exact"]
    assert not s.evaluate([["abc"]], "ab")["exact"]
    assert s.evaluate([["abc"]], "ab")["split_exact"]
    assert s.route([["X", "XX"], ["X"]], "XXX") == [(0, "XX"), (1, "X")]
    assert not s.evaluate([["a"]], "aa")["split_exact"]
    assert s.evaluate([["a"], ["a"]], "aa")["exact"]
    with pytest.raises(ValueError):
        s.evaluate([[""]], "")


def test_short_tapes():
    bank = ["", "a", "a", "b", "ab", "ba", "aba", "c", "cb", "aab"]
    rng = random.Random(512065)
    for _ in range(1300):
        data = [rng.choices(bank, k=rng.randrange(5)) for _ in range(rng.randrange(6))]
        text = "".join(rng.choices("abc", k=rng.randrange(1, 9)))
        exhaustive(data, text)
