"""Check the entire continuation against ordinary inference with the full vocabulary."""

from types import SimpleNamespace
import pytest
import torch

from equisymbol.visual_dialogue import continuous as fast, flow, network, surface
from radial.stream_visible_law import Edge
from test_visual_replay import observe

pytest_plugins = ["test_visual_dialogue_session"]


def test_extents():
    for i in range(1, 4097):
        cap = fast.ceiling(i)
        assert i <= cap < i + 128 and cap % 128 == 0 and cap <= 4096
    for j in (0, True, -1, 1.5, 4097):
        with pytest.raises(ValueError):
            fast.ceiling(j)


@torch.inference_mode()
def test_exact_histories_and_screen(caller, prepared):
    reference = flow.Reader(caller)
    subject = fast.Reader(caller)
    assert subject.lock is caller.lock and subject.delta is caller.delta
    for page in (None, prepared):
        with (
            reference.stream(page) as a,
            subject.stream(page) as b,
            subject.stream() as c,
        ):
            for typed in (False, True):
                args = ("Which time did you see?", typed)
                ref = observe(a, *args, n=6)
                subject.program.slots.fill_(float("nan"))
                trial = observe(b, *args, n=6)
                observe(c, "什么地方？", True, n=3)
                again = observe(b, *args, n=6)
                for answer, values, actions in (trial, again):
                    assert answer == ref[0] and actions == ref[2]
                    torch.testing.assert_close(values, ref[1], atol=0, rtol=0)


@torch.inference_mode()
def test_cross_bucket_and_retain(caller):
    from transformers.cache_utils import DynamicCache

    trunk = caller.trunk
    program = fast.Program(trunk)
    length = 126

    def fresh():
        torch.manual_seed(87)
        cache = DynamicCache()
        for i in range(program.depth):
            sample = tuple(
                torch.randn((1, program.shape[0], length, program.shape[1]))
                for _ in range(2)
            )
            cache.update(*sample, i)
        return cache

    cache = fresh()
    earlier = fresh()
    pos = torch.full_like(program.pos, length - 1)
    with caller.enabled():
        program.slots.fill_(float("nan"))
        program.begin(cache, pos)
        for code in (65, 966, 1, 801, 4912):
            pos.add_(1)
            ref = flow.direct(trunk, torch.tensor([[code]]), pos, earlier)
            output = program(code)
            assert torch.equal(output.scores, ref.scores)
            assert torch.equal(output.maximum, ref.maximum)
    assert program.n == 131 and cache.get_seq_length() == 126
    program.retain(cache)
    program.slots.fill_(float("nan"))
    assert cache.get_seq_length() == 131
    for left, right in zip(cache.layers, earlier.layers, strict=True):
        assert torch.equal(left.keys, right.keys) and torch.equal(
            left.values, right.values
        )
    with pytest.raises(ValueError):
        program.begin(SimpleNamespace(get_seq_length=lambda: 0), pos)


@torch.inference_mode()
def test_stop_and_reuse(caller, monkeypatch):
    project = network.projector
    count = 0

    def close(trunk, x):
        nonlocal count
        count += 1
        y = project(trunk, x)
        # Force a bounded, clean stop on every third decision for this fixture.
        y[0, surface.STOPS[0] if count % 3 == 0 else 36] = 5000
        return y

    monkeypatch.setattr(network, "projector", close)
    model = fast.Reader(caller)
    changed = surface.partner().joint.alphabet.spelling.cell("B").anonymous()

    def modify(t, prefix, menu):
        if t == 0:
            return Edge(cell=changed) if not len(prefix) else Edge(boundary="word")

    with caller.stream() as a, model.stream() as b, model.stream() as c:
        u = observe(a, "Give a sign.", True)
        v = observe(b, "Give a sign.", True)
        assert u[0] == v[0] and v[0]["valid"]
        stash = b.history.keys.layers[0].keys.clone()
        observe(c, "A much longer sentence in another tab.", True)
        assert torch.equal(stash, b.history.keys.layers[0].keys)
        more = observe(a, "Then?", True, follow=True)
        test = observe(b, "Then?", True, follow=True)
        assert more[0] == test[0] and torch.equal(more[1], test[1])
        n_before = model.program.n
        fixed = observe(b, "Finish", True, intervene=modify)
        assert fixed[0]["text"].startswith("B")
        assert model.program.n == n_before

    def cancel(*args):
        raise ValueError("cancel")

    with pytest.raises(ValueError, match="cancel"):
        model.answer("cancel this turn", typed=True, before_feedback=cancel)
    assert not model._running and not caller.delta.in_use
