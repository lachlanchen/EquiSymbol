from hashlib import sha256
import pytest
import torch
from radial.ilm.context import Context, skeleton, Field
from radial.stream_folio import Glyph
from radial.ilm import prediction as p


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return Context(skeleton())


def test_prediction_has_no_target_or_hidden_pixels(model, monkeypatch):
    page = model.input.stream("x ab cxyz")
    q = model.input.stream("a b?")
    changed = page.replace(0, Glyph(1, 1, b"\x00" * 4))
    a = model.predict(q, page, [7, 0])
    assert a.positions == (7, 0) and a.values.shape == (2, 64)
    source = (q.visual, page.visual)
    view = model._sensor.observe([source])
    hidden = torch.zeros_like(view.page[0], dtype=torch.bool)
    hidden[0, [len(q), len(q) + 7]] = True
    measured = p.masked_states(model._student, view.page, view.bank, hidden)
    torch.testing.assert_close(a.values, model._head(measured[0, [len(q) + 7, len(q)]]), atol=0, rtol=0)
    h = model.encode(q, page, teacher=True)
    assert not torch.equal(h.values, model.encode(q, changed, teacher=True).values)
    assert torch.equal(
        h.values,
        model.encode(q, page, kind="whole", teacher=True).values
        - model.encode(q, page, kind="erased", teacher=True).values,
    )

    def unavailable(*args):
        raise AssertionError("Target should never see the call")

    monkeypatch.setattr(model._teacher, "states", unavailable)
    assert torch.equal(a.values, model.predict(q, changed, [7, 0]).values)
    assert not torch.equal(a.values, model.predict(q, changed, [7, 0], erased=True).values)
    assert model.predict(q, changed, [7, 0]).compare(a).min() > 0.9999
    with pytest.raises(ValueError):
        a.compare(Field((0, 7), a.values))


@pytest.mark.parametrize("sites", [[], [False], [0, 0], [-1], [1], [0.5]])
def test_illegal_sites(model, sites):
    with pytest.raises(ValueError):
        model.predict("a", "a", sites)


def test_package(tmp_path, model):
    f = tmp_path / "view.safetensors"
    f.write_bytes(model.package())
    pin = sha256(f.read_bytes()).hexdigest()
    learner = Context.load(f, pin)
    assert torch.equal(
        learner.predict("X", "a b c", [2]).values, model.predict("X", "a b c", [2]).values
    )
    with pytest.raises(ValueError):
        learner.encode("X", "c", teacher=True)
    with pytest.raises(ValueError):
        Context.load(f, "0" * 64)
    assert learner.reader().read("X", "a").projection.text == "a"
    raw = model.package(prediction=False)
    f.write_bytes(raw)
    with pytest.raises(ValueError, match="prediction head"):
        Context.load(f, sha256(raw).hexdigest())
