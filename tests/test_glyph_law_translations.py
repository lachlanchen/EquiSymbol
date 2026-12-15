import numpy as np
import pytest
from types import SimpleNamespace

from research.glyph_law import translations as t


def replies():
    rows = []
    # Anti-correlated directional errors cancel exactly within a pair.
    for c in ("opus", "flores"):
        for i in range(6):
            for side, lang in enumerate(("en", "zh")):
                answers = {}
                for a in t.ARMS:
                    s = dict(address=0.3, repeat=0.28, assistant=0.55, dense=0.41, shared=0.42)[a]
                    if a == "shared":
                        s += (-1) ** (side + i) * 0.10
                    out = dict(grades=dict(ended_chrf=s, ended_wrong=0.05, ended=1))
                    answers[a] = out
                    if a != "assistant":
                        answers[a + "_inverse"] = out
                rows.append(dict(corpus=c, key=c + str(i), direction=lang, outputs=answers))
    return rows


def test_pair_preserving_bootstrap():
    result = t.estimates(replies(), n=6, trials=80)
    gate = t.decision(result, "shared")
    assert gate["passed"] and not gate["text_parity"]
    aggregate = result["estimates"]["macro"]["differences"]["shared_minus_address"]
    assert aggregate["wins"] == 12
    assert all(aggregate[k] == pytest.approx(0.12) for k in ("mean", "lo", "hi"))
    rng = np.random.Generator(np.random.PCG64(t.SEED))
    for corpus in ("opus", "flores"):
        ind = rng.integers(6, size=(80, 6))
        for side, k in enumerate(("en", "zh")):
            group = result["estimates"][corpus + "_" + k]["differences"]["shared_minus_address"]
            v = 0.12 + (-1) ** (ind + side) * 0.10
            assert (group["lo"], group["hi"]) == pytest.approx(np.quantile(v.mean(1), [0.025, 0.975]))


def test_failures_count():
    rows = replies()
    rows[0]["outputs"]["shared"]["grades"].update(ended=0, ended_chrf=0.0)
    gate = t.decision(t.estimates(rows, n=6, trials=100), "shared")
    assert not gate["passed"] and not gate["conditions"]["opus_en_ends"]
    q = dict(id="x", direction="en", answer="language")
    result = t.grade.translated(
        q, dict(id="x", valid=True, stop="cap", text="language", lost=0), {"answer": "other"}
    )
    assert result["ended"] == 0 and result["ended_chrf"] == result["exact"] == 0
    assert result["chrf"] > 0.99
    with pytest.raises(AssertionError):
        t.estimates(rows[1:], n=6, trials=100)


def test_repeat_physical_ink():
    def mark(i):
        return SimpleNamespace(width=1, height=1, rgba=bytes([1, 1, 1, i]))

    def read(ids):
        return t.physical_loop([mark(i) for i in ids])

    assert not read([1, 2, 3, 4] * 2)
    assert not read([1, 2, 3] * 3)
    assert read([8] + [1, 2, 3, 4] * 3) == 4
    assert read(list(range(32)) * 3) == 32
    assert not read(list(range(33)) * 3)
    assert not read([1, 2, 3, 4] * 3 + [6])
