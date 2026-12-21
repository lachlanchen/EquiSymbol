from io import BytesIO
from zipfile import ZipFile
from collections import Counter
import numpy as np
import pytest
from research.temporary_letters import study as s, emit, seal
from equisymbol.visual_dialogue import temporary_letters as m, letter_reader as lens
from test_temporary_letters import fake

pytest_plugins = ["test_shared_reader"]


def test_rational():
    r = np.random.default_rng(6)
    for n in range(1, 13):
        z = r.normal(size=(n, n))
        for method in s.ARMS:
            assert (
                tuple(map(float, seal.solve(z, method)))
                == m.integrate(z, method).scores()
            )
        if n > 2:
            assert np.isclose(seal.extra(z), m.residual(z))


def test_files():
    s.c.verify(s.PIN)
    assert len(s.locked()) == 6
    s.c.pins(s.INPUTS)


def test_signed_replay(loaded, monkeypatch):
    pg = fake(0)
    # This check uses the real tiny causal model with an explicit injected segmentation.
    im = pg.original
    model = lens.Reader(loaded)
    monkeypatch.setattr(emit.machine, "now", lambda: 1.0)
    monkeypatch.setattr(m.slots, "locate", lambda d, im: pg.sites)
    monkeypatch.setattr(seal.inputs, "fetch", lambda *a: im)
    q = ["Find the one on the right.", "Which is the first?"]
    with ZipFile(BytesIO(), "w") as zip:
        import json

        data = json.loads(json.dumps(emit.run(model, im, "first", q, zip)))
        tally = Counter()
        seal.check(data, dict(asks=q), "first", {}, zip, set(), model.detector, tally)
        assert tally["requests"] == 4 and tally["returns"] == 12
        data["queries"]["typed0"]["return_by_arm"]["cycle"]["winner"] = None
        with pytest.raises(AssertionError):
            seal.check(
                data, dict(asks=q), "first", {}, zip, set(), model.detector, tally
            )
