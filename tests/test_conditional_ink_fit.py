import pytest
import numpy as np
import torch

from research.conditional_ink import fit as f


def test_order():
    n = 19362
    a = f.order(n, 24)
    assert np.array_equal(a, f.order(n, 24))
    for e in a.reshape(f.EPOCHS, -1):
        assert np.array_equal(np.sort(e[:n]), np.arange(n))
        assert len(set(e[n:])) == len(e[n:]) == 6
    assert len(set(map(bytes, a))) == len(a)


def test_partial_fit_rejected():
    meta = dict(
        discarded=False,
        trial="pin",
        steps=24,
        total_steps=24,
        examples=17,
        images=24 * 24,
        batch=24,
        initializer="initial",
        final="final",
    )
    f.check_fit(meta)
    for k, v in (
        ("discarded", True),
        ("steps", 20),
        ("images", 24 * 23),
        ("trial", None),
        ("final", "initial"),
    ):
        with pytest.raises(ValueError):
            f.check_fit(meta | {k: v})
    trial = dict(bindings={"source": "a"}, discarded=True, steps=16, batch=24)
    f.check_trial({"source": "a"}, trial, 24)
    with pytest.raises(ValueError):
        f.check_trial({"source": "other"}, trial, 24)


def test_two_rates_two_groups():
    # Ensure the whole image tower and the two visual projections are trainable.
    model = f.m.Model()
    old, new = f.modules(model)
    assert (
        len(old) > 0
        and len(new) > 0
        and len(old) + len(new) == len(set(model.parameters()))
    )
    assert set(old) == set(model.detector.parameters()) | set(model.strips.parameters())
    assert set(old).isdisjoint(new)
    state = f.old.fingerprint(model.state_dict())
    update, extract = f.old.shadow(model, 0.995)
    assert f.old.fingerprint(extract()) == state
    with torch.no_grad():
        old[0].add_(1)
        new[0].zero_()
    update()
    assert f.old.fingerprint(extract()) != state
