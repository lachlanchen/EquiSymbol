from itertools import product
from io import BytesIO
from fractions import Fraction

import numpy as np
import pytest

from equisymbol.visual_dialogue.question_likelihood import Language, Volume, competition


A, B, C, D = [bytes([i]) * 32 for i in range(4)]


def enum(page, q, ps, n, at=0):
    if at == len(q):
        return 1
    u = Fraction(1, n * 32)
    mass = (1 - Fraction(1, 32)) * ps[at] * enum(page, q, ps, n, at + 1)
    for length in range(1, n + 1):
        if length > len(page) or length > len(q) - at:
            mass += u * ps[at] * enum(page, q, ps, n, at + 1)
        else:
            for start in range(len(page) + 1 - length):
                if q[at : at + length] == page[start : start + length]:
                    mass += (
                        u * enum(page, q, ps, n, at + length) / (len(page) + 1 - length)
                    )
    return mass


@pytest.mark.parametrize("size", [1, 8])
def test_small(size):
    tables = Language.fit([(A, B, A), (B, A), (B,)])
    pages = ((), (A, A, A), (A, B, B))
    bank = Volume(tables, pages)
    for n in range(5):
        total = np.zeros(3)
        for line in product((A, B, C), repeat=n):
            ends, _, lp = bank.scores(line, size=size)
            base = np.exp2(np.diff(lp))
            actual = np.exp2(ends[0] + lp[-1])
            total += actual
            for j, row in enumerate(pages):
                assert actual[j] == pytest.approx(
                    float(enum(row, line, base, size)), abs=1e-14
                )
            preds = bank.predict(line, (1, 1, 1), size=size)
            assert preds.winner == np.argmax(ends[0])
        assert np.allclose(total, 1.0, rtol=0.0, atol=2e-13)


def test_end_contexts_and_unknowns():
    lang = Language.fit([(A, B), (C, A), (A,)])
    out = Volume(lang, [(B, D), (A, C, D)])
    assert out.classes == 5

    def prob(x):
        return float(2 ** np.diff(lang.log_history(x, out.classes))[-1])

    assert prob([B]) == pytest.approx(1.5 / 7.5)
    assert prob([A, B]) == pytest.approx((1 + 4 * 1.5 / 7.5) / 5)
    assert prob([A, B, A]) == pytest.approx(prob([A]), abs=1e-15)
    for hist in ((), (B,), (D,), (C, A), (A, B, A, C, A)):
        assert sum(
            prob(hist + (s,)) for s in (A, B, C, D, bytes([11]) * 32)
        ) == pytest.approx(1.0)


def test_posterior_and_store():
    train = [(A, B, A)] * 4 + [(C,)]
    x = Language.fit(train)
    buf = BytesIO()
    x.dump(buf)
    buf.seek(0)
    y = Language.load(buf)
    assert y.support == x.support
    assert y.counts == x.counts
    assert y.alphabet == x.alphabet
    volume = Volume(y, [(A,) * 6, (A,) * 6, (), (B,)])
    a = volume.predict([A] * 5, [1, 1, 1, 0])
    assert a.winner == 0 and a.margin == 0
    assert a.contributions
    for i, j, k, occurs, p in a.contributions:
        assert k == 0 and occurs == 7 - (j - i) and 0 < p < 1
    assert list(competition([3, 2, 3, 1])) == [1, 3, 1, 4]
    assert volume.predict([], [-1, 0, -3, -99]).winner == 1
    with pytest.raises(ValueError):
        volume.predict([A], [1])
    with pytest.raises(TypeError):
        volume.predict("hello", [0] * 4)


def test_log_domain():
    x = Language.fit([(A,) * 128])
    v = Volume(x, [(C,) * 20, ()])
    out = v.predict([C] * 512, [0, 1])
    assert out.bits_saved > 1500 and out.winner == 0
