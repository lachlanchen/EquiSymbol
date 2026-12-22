from collections import Counter
import numpy as np
import pytest
from research.bilingual_evidence import (
    metrics as m,
    statistics as st,
    access as a,
    recount as r,
    result,
)


def test_no_unsealed_release():
    for before, after in (("", "abc"), ("abc", "")):
        with pytest.raises(ValueError, match="both"):
            a.pin(before, after, True)


def test_geometry_exact_and_real_area():
    rng = np.random.default_rng(911)
    for _ in range(120):
        target = rng.integers(500, size=8).tolist()
        reply = [21, 32, 280, 299]
        p = m.overlap(reply, target)
        t = r.physical(target, reply)
        assert np.allclose(p, [float(k) for k in t], rtol=0, atol=1e-13)
        assert t[0] <= t[1]
    assert r.physical([0, 0, 6, 0, 6, 4, 0, 4], [3, 0, 6, 4])[0] == r.Q(1, 2)
    assert r.physical([4, 2] * 4, [3, 0, 6, 4])[0] == 0


def test_scalar_and_edit():
    assert r.edit("visually", "visual") == 2
    assert r.edit("123", "中国abc") == 5
    if not m.package().is_dir():
        pytest.skip("Use the pinned private scoring environment")
    record = dict(text="台湾", stop="end", complete=True)
    assert m.spelling(record, "臺灣")["strict"]
    partial = record | dict(text="abc", stop="cap", complete=False)
    assert m.spelling(partial, "ABC")["tc"] == 1.0
    assert not m.spelling(partial, "ABC")["strict"]
    assert m.spelling(partial, "abbbbb")["tc"] == 0
    assert m.spelling(partial, "abd")["tc"] == pytest.approx(2 / 3)


def test_group_average_with_unequal_number_of_questions():
    rng = np.random.default_rng(45)
    raw = rng.normal(size=(7, 3))
    names = list("aabcccc")
    ix = np.array([0, 0, 1, 2, 2, 2, 2])
    expected = []
    for ids in np.random.default_rng(41).integers(3, size=(75, 3)):
        chosen = np.concatenate([raw[ix == k] for k in ids], axis=0)
        expected.append(chosen.mean(axis=0))
    lo, hi = st.rolled(raw, names, 41, 75)
    assert np.allclose(np.percentile(expected, [2.5, 97.5], axis=0), np.stack((lo, hi)))


@pytest.mark.parametrize("suite", ["fixed", "field"])
def test_combined_aggregation_and_literal_recount(suite, tmp_path):
    if not m.package().is_dir():
        pytest.skip("Use the pinned private scoring environment")
    gold = [
        dict(
            question_id=j,
            answer="共计 5",
            question="How many?",
            evidence=[1, 0, 5, 0, 5, 4, 1, 4],
        )
        for j in range(8)
    ]
    data = []
    rng = np.random.default_rng(4237)
    _, arms, seed = a.config(suite)
    for j, item in enumerate(gold):

        def reply():
            stop = "end" if rng.integers(4) else "limit"
            return dict(
                text="共计 " + str(rng.integers(5, 7)),
                box=[1, 0, int(rng.integers(2, 6)), 4],
                stop=stop,
                complete=stop == "end",
            )

        x = {k: reply() for k in arms}
        rec = dict(
            arms=x,
            rgb=str(j // 3),
            supporting=dict(auxiliary=False, spelling=True, optical=True),
            seen=[],
            printable=True,
            visible=True,
            donor_visible=True,
            proof=dict(corrected=None, combined=None),
            moves={k: dict(site=False, crop=False) for k in ("corrected", "combined")},
        )
        rec["grade"] = m.grade(rec, item)
        r.original(item, rec, rec, Counter(text_drift=0.0, geometry_drift=0.0))
        data.append(rec)
    table = st.compare(data, suite, "all")
    outcome = r.effects(data, table, suite, seed)
    assert outcome["contrasts"] == len(st.pairings(suite)) * len(st.METRICS)
    if (m.s.IN / "eval.py").exists():
        trial = m.evaluate(gold, data, [arms[0]], where=tmp_path)
        assert result.validate(trial, table) < 1e-12
