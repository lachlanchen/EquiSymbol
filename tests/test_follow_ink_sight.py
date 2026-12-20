import numpy as np
from research.follow_ink import sight as s, grade
from test_follow_ink_grade import example


def test_blind_and_moving():
    a = [[0, 0.7], [1, 0.3]]
    b = [[2, 1.0]]
    x = [0.35, 0.15, 0.5]
    y = s.attention(x, x, a, b)
    assert y["disjoint"] and not y["blind_excluded"]
    assert y["assignment"] == 0 and not y["different"]
    assert abs(y["movement"] - y["implied"]) < 1e-12
    z = s.attention([0.69, 0.30, 0.01], [0.002, 0.008, 0.99], a, b)
    assert z["blind_excluded"] and z["both_prefer"] and z["both"]
    assert s.attention(x, x, a, a)["disjoint"] is False
    bad = s.attention([0.01, 0.09, 0.9], [0.8, 0.1, 0.1], a, b)
    assert not bad["blind_excluded"] and bad["both_reversed"]
    assert bad["assignment"] == -1


def test_numerical_bounds():
    rng = np.random.default_rng(0)
    for k in range(1, 15):
        for _ in range(15):
            p, q = rng.random((2, 2 * k))
            a = list(enumerate(rng.random(k)))
            b = list(enumerate(rng.random(k), k))
            y = s.attention(p, q, a, b)
            for side in ("left", "right"):
                assert y[side]["hit"] or not y[side]["certified"]


def test_resample_alignment():
    targets = {}
    scores = {}
    rows = []
    for lang, n in zip(("en", "zh", "de"), (67, 89, 61), strict=True):
        scores[lang], targets[lang] = example(n, 50, 33, 21, (8, 10))
        for i in range(n * 2):
            arms = {}
            for a in s.ARMS:
                good = i // 2 < {"write": 33, "follow": 50, "public": 21}.get(a, 0)
                arms[a] = {
                    v: dict(exact=i in (8, 10) if v == "exchanged" else good)
                    for v in s.g.views(a)
                }
            rows.append(dict(lang=lang, arms=arms))
    s.recount(rows, dict(languages=scores, contrasts=grade.comparison(targets)))
