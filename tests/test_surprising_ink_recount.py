import copy
import pytest
from research.surprising_ink import recount as a, assess as b


def test_sentence_comparison_without_impression():
    unaltered = [1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1]
    changed = [1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1]
    cases = {"readings": [unaltered, changed] * 4, "nonshort": False}
    glyph = {a.digest(ch, 0): ch for ch in "我已己"}
    v = dict(ink=a.digest("已", 0), site=1, log_odds=-0.1)
    record = {
        "ink": [a.digest(ch, 0) for ch in "我己"],
        "arms": {m: dict(offer=v) for m in a.g.ARMS},
    }
    a.compare(cases, record, "我己", "我已", 0, glyph)
    bad = copy.deepcopy(cases)
    bad["readings"][0][13] = 0
    with pytest.raises(ValueError):
        a.compare(bad, record, "我己", "我已", 0, glyph)


def test_independent_bootstrap(monkeypatch):
    monkeypatch.setattr(b.s, "DOMAINS", ["trial", "study"])
    right = [1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1]
    wrong = [1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1]
    rows = [
        dict(
            domain=d,
            group=str(i // 2),
            readings=[(right if (j + i) % 3 == 0 else wrong) for j in range(8)],
        )
        for d in b.s.DOMAINS
        for i in range(25)
    ]
    assert a.exact_bs(rows, b.bounds(rows), b.s.DOMAINS, b.DRAWS, b.s.SEED) == 0
