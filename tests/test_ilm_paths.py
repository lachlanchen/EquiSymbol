"""Exact drawing order, divergent cache entries and genuine stop competition."""

from math import log
from types import SimpleNamespace
import pytest
import torch
from equisymbol import paths

p = paths.net
law = paths.law


def tiny(kind=law.Shared):
    torch.manual_seed(911)
    cfg = p.Configuration(
        page=p.Page(channels=12, heads=2, hidden=56, depth=1, groups=12),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=2,
        groups=24,
        distance=8,
    )
    bank = torch.randint(256, (515, 256), dtype=torch.uint8)
    w = p.Writer(cfg, canvas=kind(bank)).eval()
    px = torch.rand((4, 8, 384))
    roles = torch.zeros((4, 8), dtype=torch.long)
    roles[:, 0] = 1
    roles[0] = 1
    return w, px, roles


def layout(result):
    events = result.events
    return result.stop, tuple((a.verb, a.begin, a.end, a.ink) for a in events)


@pytest.mark.parametrize("n", [257, 259, 515, 37729])
@torch.inference_mode()
def test_stable_top_k(n):
    torch.manual_seed(55 + n)
    x = torch.randn(5, 256)
    for kind in (law.Shared, law.Dense):
        head = kind(torch.randint(256, (n, 256), dtype=torch.uint8))
        for scale in (1.0, 0.0):
            y = x * scale
            got = paths.shortlist(head, y, 4)
            full = head.log_distribution(y)
            # Native order uses raw logits, including the pre-normalization group sum.
            if kind == law.Dense:
                score = head.rows(y)
            else:
                coarse = head.root(y) + head.bias
                local = head.inside(head.project(y)[:, None], torch.arange(head.groups)).log_softmax(-1)
                column = coarse[:, 256:, None] + local
                score = torch.cat((coarse[:, :256], column.flatten(1)[:, : n - 256]), 1)
            expected = score.argsort(dim=-1, descending=True, stable=True)[:, :4]
            assert torch.equal(got.indices, expected)
            assert torch.equal(got.indices[:, 0], head.choose(y))
            torch.testing.assert_close(-got.nats.float(), full.gather(1, expected), atol=4e-5, rtol=1e-5)


@torch.inference_mode()
def test_cutoff_keeps_equal_group():
    # Singleton final group and a high direct score tie. Bank order keeps direct first.
    head = law.Shared(torch.zeros(513, 256, dtype=torch.uint8))
    head.root.weight.zero_()
    head.root.weight[:4, 0] = 11
    head.root.weight[-1, 0] = 11
    result = paths.shortlist(head, torch.ones(1, 256), 4)
    assert result.groups.tolist() == [1] and result.indices.tolist() == [[0, 1, 2, 3]]
    head.root.weight[-1, 0] = 11.5
    result = paths.shortlist(head, torch.ones(1, 256), 4)
    assert result.groups.tolist() == [1] and result.indices.tolist() == [[512, 0, 1, 2]]
    head.root.weight[-1, 0] = 10
    assert paths.shortlist(head, torch.ones(1, 256), 4).groups.tolist() == [0]


@pytest.mark.parametrize("kind", [law.Shared, law.Dense])
@torch.inference_mode()
def test_greedy_and_cache(kind):
    w, x, r = tiny(kind)
    for bias in (p.LIFT, p.HALT, p.DRAW, p.FIND):
        w.choose.bias.zero_()
        w.choose.bias[bias] = 10
        expected = paths.step.predict(w, x, r, maximum=7, width=4)
        got = paths.search(w, x, r, maximum=7, width=4, paths=1)
        assert list(map(layout, expected)) == [layout(g.emission) for g in got]
        fast = paths.search(w, x, r, maximum=7, width=4)
        slow = paths.search(w, x, r, maximum=7, width=4, cache=False)
        for a, b in zip(fast, slow, strict=True):
            assert layout(a.emission) == layout(b.emission)
            assert a.cost == pytest.approx(b.cost, abs=3e-5)
            assert a.live_paths <= a.evaluated_paths and a.inspected_groups <= a.possible_groups
            assert a.all_inspected <= a.all_possible
        if bias == p.DRAW:
            assert all(a.emission.stop == "width" for a in fast)
        if bias == p.HALT:
            assert all(a.emission.stop == "eos" and a.steps == 1 for a in fast)
    w.choose.bias[p.DRAW] = 15
    prefix = p.Canvas(
        torch.rand(4, 2, 3, 256),
        torch.zeros((4, 2), dtype=torch.long),
        torch.ones((4, 2), dtype=torch.long),
    )
    greedy = paths.step.predict(w, x, r, maximum=4, prefix=prefix)
    a = paths.search(w, x, r, prefix=prefix, maximum=4, paths=1)
    assert list(map(layout, greedy)) == [layout(g.emission) for g in a]
    for bad in [True, 0, 1.2, -1, 10]:
        with pytest.raises(ValueError):
            paths.search(w, x, r, paths=bad)
    with pytest.raises(ValueError):
        paths.search(w, x, r, prefix=prefix, maximum=24)


@torch.inference_mode()
def test_winning_second_drawing_and_stop(monkeypatch):
    # First branch A, B with probabilities .6, .4, then A stops with
    # probability .51 while B stops with probability .99. Both paths
    # have length two. Width two recovers B with probability .396.
    writer, x, r = tiny(law.Dense)
    writer.paint.rows.weight.zero_()
    writer.paint.rows.weight[:, 0] = -100.0
    writer.paint.rows.weight[:2, 0] = torch.tensor([log(0.6), log(0.4)])
    writer.paint.bank.zero_()
    writer.paint.bank[1].fill_(255)

    def decode(memory, history, past=None, cache=False):
        value = history.ink[:, :, 0, 0] * 2
        value[history.event == p.BEGIN] = -1.0
        return value[..., None], None

    def verbs(memory, h):
        first = h[..., 0] < 0
        finish = torch.where(h[..., 0] > 1.0, 0.99, 0.51)
        logits = torch.full((*first.shape, 5), -torch.inf)
        logits[:, :, p.DRAW] = torch.where(first, 0.0, torch.log1p(-finish))
        logits[:, :, p.HALT] = torch.where(first, -torch.inf, finish.log())
        return logits

    monkeypatch.setattr(writer, "decode", decode)
    monkeypatch.setattr(writer, "verbs", verbs)
    monkeypatch.setattr(writer.stroke, "forward", lambda h: torch.ones((len(h), 256)))
    for width, ink, prob in ((1, 0, 0.306), (2, 255, 0.396), (4, 255, 0.396)):
        got = paths.search(writer, x, r, paths=width, cache=False, maximum=4)
        assert all(
            a.emission.stop == "eos" and a.emission.events[0].ink == bytes([ink]) * 256 for a in got
        )
        assert all(a.cost == pytest.approx(-log(prob), abs=1e-6) for a in got)
        assert all(a.normalized == pytest.approx(-log(prob) / (7 / 6) ** 0.6, abs=1e-6) for a in got)


def test_requires_real_pen():
    with pytest.raises(TypeError):
        paths.branch(SimpleNamespace())
