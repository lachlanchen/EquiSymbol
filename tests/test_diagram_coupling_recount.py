import pytest
import numpy as np
from research.diagram_coupling import recount as r, series, assess
from equisymbol.visual_dialogue import diagram_three as m, diagram_coupling as d
from test_diagram_coupling_assess import toy


def test_integers_and_roundoff():
    gen = np.random.default_rng(56)
    for i in range(300):
        values = gen.integers(-64, 65, (12, 4)) / 16
        if not i:
            values.fill(2)
        obs = {
            k: dict(utilities=v, raw=32 + int(np.argmax(v)))
            for k, v in zip(series.ORDER, values, strict=True)
        }
        answers, energy = r.decode(obs)
        pix = [obs[k]["utilities"] for k in series.views("ink")["crossed"]]
        measured = m.check(pix)
        assert answers["crossed"] == np.argmax(measured["e"])
        assert energy == pytest.approx(d.decompose(pix)["energy"])
        for k, z in enumerate(measured["estimates"]):
            assert answers["omit" + str(k)] == np.argmax(z)
        for mode, layouts in (("exchanged", d.CROSSED), ("conventional", d.TOGETHER)):
            x = [obs[k]["utilities"] for k in series.views("ink")[mode]]
            assert answers[mode] == np.argmax(d.shifted(x, layouts).mean(0))


def test_recount():
    z = toy(40)
    table = assess.table(z)
    receipt = r.counts(z, table)
    assert receipt["max_difference"] < 1e-14
    table["contrasts"]["crossed-typed"]["lower"] -= 0.001
    with pytest.raises(AssertionError):
        r.counts(z, table)
