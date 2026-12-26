"""Resume across fresh adapter scopes and verify isolation from the untouched branch."""

from copy import copy
from types import SimpleNamespace as NS

import pytest
import torch

from equisymbol import coupled, ilm_room, reading_recipes as rr
from equisymbol.visual_dialogue import reading_notebook as n, network
from test_reading_desk import owner as reader_fixture, outcome  # noqa: F401

pytest_plugins = ["test_shared_reader"]


@pytest.fixture
def app(request):
    base = request.getfixturevalue("reader_fixture")
    delta = (
        network.Update(base.net.model, blocks=1, rank=2).eval().requires_grad_(False)
    )
    ink = copy(base)
    ink.about = dict(base.about, adapter_sha256="fixture", arm="ink")
    return NS(
        _gate=coupled.Gate(base, delta), _desk=NS(reader=base), _ink=ink, about={}
    )


def test_identical_fresh_and_retained_attention(app, page):
    # Compare with one uninterrupted real attention cache under the same low-rank map.
    with app._gate.turn(ink=True):
        nb = n.Notebook(app._ink)
        a = nb.ask("This?", page=page, mode="whole", sight=True)
        b = nb.ask("Other?", mode="whole", sight=True, follow=True)
    first, state = rr.reply(app, "ink", None, "This?", page=page, sight=True)
    assert outcome(a.reply) == outcome(first.reply)
    earlier = n.clone(state.state.history)
    second, current = rr.reply(app, "ink", state, "Other?", sight=True, follow=True)
    assert outcome(b.reply) == outcome(second.reply)
    assert current is not None and n.same_bits(current.state.history, nb.history)
    assert second.reply.turn.result.reused > 0
    assert not app._gate.active and not app._gate.delta.in_use
    assert n.same_bits(state.state.history, earlier)


def test_do_not_bridge_owners_or_stale_weights(app, page):
    _, saved = rr.reply(app, "ink", None, "Hi", sight=True)
    assert saved is not None
    for mode, kw in (("gain", {}), ("tile", {}), ("ink", dict(page=page))):
        with pytest.raises(ValueError):
            rr.reply(app, mode, saved, "Next?", follow=True, **kw)
    with app._ink.net.lm_head.register_forward_hook(lambda *args: None):
        with pytest.raises(ValueError):
            rr.reply(app, "ink", saved, "Next?", follow=True)

    def crash(*_):
        raise RuntimeError("Writer disconnected")

    with pytest.raises(RuntimeError, match="disconnected"):
        rr.reply(app, "ink", saved, "Next?", follow=True, before_feedback=crash)
    assert not app._gate.active and not app._gate.delta.in_use
    with torch.no_grad():
        next(app._gate.delta.parameters()).add_(0.05)
    with pytest.raises(ValueError):
        rr.reply(app, "ink", saved, "Next?", follow=True)


def test_room_rejects_cross_model_follow(app):
    with ilm_room.Room(app, 0) as room:
        key = "a" * 32
        row = room.dispatch(key, dict(op="hello"), lambda _: None)

        def send(last, arm, follow):
            return room.dispatch(
                key,
                dict(
                    op="write",
                    tab=last["tab"],
                    version=last["version"],
                    arm=arm,
                    follow=follow,
                    input={"kind": "text", "value": "Hi?"},
                    sight=True,
                    limit=4,
                ),
                lambda _: None,
            )

        first = send(row, "ink", False)
        assert first["follow"] and first["history_arm"] == "ink"
        with pytest.raises(ValueError):
            send(first, "original", True)
        second = send(first, "ink", True)
        assert second["answer"]["trace"]["reused"] > 0
        original = send(second, "original", False)
        assert original["history_arm"] == "original"
        assert original["answer"]["trace"]["reused"] == 0
        with pytest.raises(ValueError):
            send(original, "ink", True)
        assert send(original, "original", True)["history_arm"] == "original"
