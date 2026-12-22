import pytest
from equisymbol import matched_quotation as q
from equisymbol import read_matched as cli


def test_thresholds():
    limits = {k: [0.1, -0.2] for k in (*q.ARMS, "transport")}
    scores = {
        k: 0.0 for k in (*q.prior.COMPONENTS, *q.ARMS, *["p_" + k for k in q.ARMS])
    }
    got = q.decisions(0, scores, limits)
    assert set(got) == set(q.METHODS)
    assert got["matched"] and got["zero_owner"] and not got["cal_matched"]
    assert not got["transport"] and q.decisions(1, scores, limits)["transport"]
    assert q.decisions(1, scores, limits)["cal_matched"]
    assert cli.SCALE.name == "fit.json"
    with pytest.raises(ValueError):
        q.decisions(0, dict(scores, matched=float("nan")), limits)


def test_minimal():
    limits = {k: [None, None] for k in ("matched", "transport")}
    scores = {k: 0.0 for k in q.prior.COMPONENTS}
    scores.update(matched=-0.1, p_matched=1.0)
    out = q.decisions(1, scores, limits)
    assert out["cal_matched"] and out["support_matched"] and not out["matched"]
    del scores["matched"]
    with pytest.raises(ValueError):
        q.decisions(1, scores, limits)
