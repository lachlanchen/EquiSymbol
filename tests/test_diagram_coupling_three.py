import numpy as np
import pytest
from equisymbol.visual_dialogue import diagram_three as tri, diagram_coupling as m


def test_inverse_on_every_basis():
    for idx in range(16):
        scores = np.zeros((4, 4))
        scores.flat[idx] = 1.0
        checked = tri.check(scores)
        assert checked["gap"] >= 0 and not checked["stable"]
    with pytest.raises(ValueError):
        tri.estimate(scores)
    with pytest.raises(ValueError):
        tri.estimate(scores[1:], 5)


def test_three_when_biased():
    rng = np.random.default_rng(3088)
    for _ in range(80):
        v, p, mk, b = rng.normal(size=(4, 4))
        scores = np.zeros((4, 4))
        for r, s in enumerate(m.CROSSED):
            for i in m.ORDER:
                scores[r, s.tag[i]] = v[i] + p[s.slot[i]] + mk[s.tag[i]] + b[r]
        report = tri.check(scores)
        assert report["stable"] and np.allclose(report["estimates"], v - v.mean())
        assert all(int(np.argmax(z)) == int(v.argmax()) for z in report["estimates"])


def test_noisy():
    rng = np.random.default_rng(1273)
    seen = set()
    for z in rng.normal(size=(500, 4, 4)):
        log = tri.check(z)
        seen.add((log["stable"], len(set(np.argmax(log["estimates"], axis=1))) == 1))
    assert seen == {(True, True), (False, True), (False, False)}
