"""Exercise feedback of genuine images, addresses and control marks through the same weights."""

import pytest
import torch
from torch import nn

from equisymbol import visual_steps as v
from radial import glyph_law as glyph
from radial import stream_visible_reply as b
from radial import stream_visible_steps as s


class Page(nn.Module):
    def forward(self, x, tags, *, features, attend):
        return x[..., -256:]


def bank(n=1801):
    return glyph.Shared(torch.randint(0, 256, (n, 256), dtype=torch.uint8))


def fixture():
    torch.manual_seed(40103)
    m = b.Writer(b.Configuration(depth=2, groups=64), context=Page(), canvas=bank()).eval()
    m.requires_grad_(False)
    return m


def paper(m, short=False, blank=False):
    roles = torch.tensor([[1, 0, 0, 0, 0, 10, 0, 0, 0, 16, 16, 16]])
    if short:
        roles = roles[:, :4]
    if blank:
        roles[roles == 0] = 2
    stamps = torch.randint(0, 256, (*roles.shape, b.AREA), dtype=torch.uint8)
    x = torch.cat([torch.zeros(1, roles.size(1), 128), stamps.float() / 255], -1)
    return x, roles, m.encode(x, roles), stamps


def force(m, action):
    m.choose.bias.zero_()
    m.choose.bias[action] = 50.0


def compare(actual, expected):
    assert actual.stop == expected.stop
    for a, e in zip(actual.events, expected.events, strict=True):
        assert (a.verb, a.ink, a.begin, a.end, a.inspected, a.ties) == (
            e.verb,
            e.ink,
            e.begin,
            e.end,
            e.inspected,
            e.ties,
        )
        for field in ("address", "next_bound", "logp"):
            gold = getattr(e, field)
            other = getattr(a, field)
            if gold is None:
                assert other is None
            else:
                assert other == pytest.approx(gold, abs=5.0e-6)


@torch.inference_mode()
def test_hidden_feedback_and_retained_prefix():
    m = fixture()
    _, _, memory, stamps = paper(m)
    cache = v.Temporal.make(m, 24, 16)
    cache.begin(memory)
    turn = s.fresh(1, "cpu")
    record = None
    for i, op in enumerate([b.FIND, b.LIFT, b.DRAW, b.BREAK, b.DRAW, b.LIFT]):
        force(m, op)
        if i == 3:
            cache.begin(memory, record)
        original, record = m.decode(memory, turn, past=record, cache=True)
        replay = cache.take(m, turn)
        torch.testing.assert_close(replay, original)
        for actual, ref in zip(cache.history, record, strict=True):
            for values, target in zip(actual, ref, strict=True):
                torch.testing.assert_close(values[:, :, : i + 1], target)
        turn = s.feed(stamps, s.decide(m, memory, original, torch.ones(1, dtype=torch.bool)))
    cache.begin(paper(m, True)[2])
    assert not cache.keys[:, :, 4:].any() and not cache.valid[:, 4:].any()
    assert all(not x.any() for kv in cache.history for x in kv)
    assert cache.position.item() == 0


@torch.inference_mode()
@pytest.mark.parametrize("action", [b.DRAW, b.FIND, b.BREAK, b.LIFT, b.HALT])
def test_decisions(action):
    m = fixture()
    slot = v.Slot(m, 24, 16, capture=False)
    force(m, action)
    for shrink, limit in [(False, 4096), (True, 1)]:
        x, roles, memory, stamps = paper(m, shrink)
        decoded = slot.decode(memory, stamps, maximum=8, width=limit)
        (original,) = s.predict(m, x, roles, maximum=8, width=limit)
        assert original.events[0].verb == action or original.stop == "width"
        compare(decoded, original)
    if action == b.LIFT:
        assert slot.counts["lift"] > 0
        x, roles, memory, stamps = paper(m, blank=True)
        decoded = slot.decode(memory, stamps, maximum=5)
        assert all(e.verb != b.LIFT for e in decoded.events)
        compare(decoded, s.predict(m, x, roles, maximum=5)[0])


@torch.inference_mode()
def test_prefix_replaced_before_the_next_mark():
    m = fixture()
    slot = v.Slot(m, 16, 8, capture=False)
    x, roles, memory, stamps = paper(m)
    force(m, b.DRAW)
    states = []
    for mark in (stamps[:, 2:3], stamps[:, 7:8], stamps[:, 2:3]):
        prefix = b.display(
            stamps, mark, torch.tensor([[b.DRAW]]), torch.tensor([[0]]), torch.tensor([[0]])
        )
        out = slot.decode(memory, stamps, prefix=prefix, maximum=7)
        states.append(slot.state.history[0][0][0, :, 1].clone())
        compare(out, s.predict(m, x, roles, prefix=prefix, maximum=7)[0])
    assert slot.counts["prefix"] == 3
    assert not torch.equal(states[0], states[1])
    assert torch.equal(states[0], states[2])
    with pytest.raises(ValueError):
        slot.decode(memory, stamps, prefix=prefix, maximum=8)


@torch.inference_mode()
def test_hierarchical_bound_with_ties_and_padding():
    m = fixture()
    h = torch.zeros(1, glyph.WIDTH)
    h[0, 0] = 1
    out = m.paint
    for w in out.parameters():
        w.zero_()
    # Uniform root per physical leaf, including the partial last group.
    _, score, outside = v.drawing(out, h)
    assert score <= outside
    x, roles, memory, stamps = paper(m)
    force(m, b.DRAW)
    slot = v.Slot(m, 16, 8, capture=False)
    got = slot.decode(memory, stamps, maximum=2)
    compare(got, s.predict(m, x, roles, maximum=2)[0])
    assert slot.counts["outside"] == 2
    for at in [0, 23, glyph.DIRECT + 1, len(out.root.weight) - 1]:
        out.root.weight.zero_()
        out.root.weight[at, 0] = 25
        idx, score, outside = v.drawing(out, h)
        assert score > outside
        assert idx.item() == out.choose(h).item() == out.log_distribution(h).argmax().item()
    out.root.weight.zero_()
    out.root.weight[glyph.DIRECT + 2 : glyph.DIRECT + 5, 0] = 20
    idx, score, outside = v.drawing(out, h)
    assert score > outside
    assert idx.item() == glyph.DIRECT + glyph.FAN * 2


def test_reject_capture_and_invalid_limits():
    m = fixture()
    with pytest.raises(ValueError):
        v.Slot(m, 8, 10, capture=True)
    with pytest.raises(ValueError):
        v.Slot(m, 8, 65, capture=False)
    x, roles, memory, stamps = paper(m)
    with pytest.raises(ValueError):
        v.Slot(m, 8, 10, capture=False).decode(memory, stamps, maximum=1)
    m.train()
    with pytest.raises(ValueError):
        v.Slot(m, 8, 6, capture=False)
