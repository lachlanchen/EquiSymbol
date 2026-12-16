"""Exercise the actual attention cache, visible prefix and repair solver on CPU."""

import pytest
import torch

from equisymbol.rapid import Replay, _proposal, law, net, steps


def writer(n=1841):
    torch.manual_seed(3180)
    cfg = net.Configuration(
        page=net.Page(channels=12, heads=2, hidden=56, depth=1, groups=12),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=3,
        groups=24,
        distance=8,
    )
    model = net.Writer(cfg, canvas=law.Shared(torch.randint(256, (n, 256), dtype=torch.uint8))).eval()
    pixels = torch.rand(1, 16, net.EYE)
    roles = torch.tensor([[1, 0, 0, 0, 2, 0, 3, 0, 0, 0, 0, 0, 4, 0, 0, net.SOURCE_PAD]])
    return model, pixels, roles


def compare(replay, pixels, roles, **kw):
    expected = steps.predict(replay.writer, pixels, roles, **kw)[0]
    result, counts = replay.run(pixels, roles, **kw)
    assert result.stop == expected.stop
    assert result.size == expected.size
    assert counts.examined == len(result.events) + int(result.stop == "width")
    assert counts.tentative >= counts.examined
    assert counts.tentative <= 4 * counts.calls
    assert len(result.events) == len(expected.events)
    for a, b in zip(result.events, expected.events, strict=True):
        assert (a.verb, a.begin, a.end, a.ink) == (b.verb, b.begin, b.end, b.ink)
        assert a.logp == pytest.approx(b.logp, abs=3e-6)
        if a.verb == net.LIFT:
            assert a.address == pytest.approx(b.address, abs=3e-6)
    return result, counts


@torch.inference_mode()
@pytest.mark.parametrize("n", [257, 515, 1841, 37729])
def test_stable_proposal(n):
    head = writer(n)[0].paint
    x = torch.randn(53, 256)
    predicted, certain = _proposal(head, x)
    assert (predicted >= 0).all() and (predicted < n).all()
    torch.testing.assert_close(predicted[certain], head.choose(x)[certain])
    # Zero scores at all leaves. A visible tie must go to the first
    # direct image, never to a padded position of the last group.
    head.root.weight.zero_()
    head.members.weight.zero_()
    predicted, certain = _proposal(head, x)
    assert (predicted == 0).all()
    assert certain.all() if head.groups <= 4 else not certain.any()
    if head.groups > 4:
        # Excluded equality is *not* a successful certificate.
        head.bias[0] = head.bias[256]
        predicted, certain = _proposal(head, x)
        assert not certain.any() and (predicted == 0).all()
        head.bias[0] += 1
        assert _proposal(head, x)[1].all()
    # Last partial group wins exactly its first legal image.
    head.bias[-1] = 20
    predicted, certain = _proposal(head, x)
    assert certain.all() and (predicted == law.DIRECT + law.FAN * (head.groups - 1)).all()
    if head.groups > 1:
        head.bias[256:] = head.log_size
        head.bias[256:258] += 30
        predicted, certain = _proposal(head, x)
        assert certain.all() and (predicted == 256).all()
        torch.testing.assert_close(predicted, head.choose(x))


@torch.inference_mode()
@pytest.mark.parametrize("op", range(5))
def test_cache_overflow_reset_and_end(op):
    w, px, r = writer(515)
    w.choose.bias[op] += 20
    replay = Replay(w, 16, 17, graph=False)
    out, c = compare(replay, px, r, maximum=17)
    assert len(out.events) == (1 if op == net.HALT else 17)
    assert c.copies == (17 if op == net.LIFT else 0)
    assert c.calls == (1 if op == net.HALT else 17 if op == net.LIFT else 5)
    # Reuse after changing every pixel (and removing the tail).
    second, c = compare(replay, 1 - px[:, :8], r[:, :8], maximum=9, width=1, full=True)
    if op in (net.LIFT, net.DRAW):
        assert second.stop == "width" and second.size <= 1
    if op == net.LIFT:
        third, c = compare(replay, px, torch.ones_like(r), maximum=9)
        assert not c.copies and all(e.verb != op for e in third.events)


@torch.inference_mode()
def test_discard_uncertified_draw_continuations():
    w, px, r = writer()
    w.choose.bias[net.DRAW] += 20
    # Groups have equal upper bounds, members still depend on the
    # visible state. A tentative four-group solution is insufficient.
    w.paint.root.weight.zero_()
    w.paint.bias[:256] = -100
    replay = Replay(w, 16, 17, graph=False)
    out, c = compare(replay, px, r, maximum=17)
    assert c.drawings_repaired == 17 and c.tentative == 62 and c.calls == 17
    assert len({e.ink for e in out.events}) > 1


@torch.inference_mode()
@pytest.mark.parametrize("length", [1, 4, 9])
def test_arbitrary_visual_prefix(length):
    w, px, r = writer(515)
    w.choose.bias[net.DRAW] += 20
    replay = Replay(w, 16, 17, graph=False)
    prefix = net.Canvas(
        torch.rand(1, length, 3, 256),
        torch.tensor([[net.INK, net.LOOKUP, net.FIELD] * 3])[:, :length],
        torch.tensor([[3, 0, 0] * 3])[:, :length],
    )
    before = tuple(x.clone() for x in prefix)
    compare(replay, px, r, maximum=17 - length, prefix=prefix)
    for a, b in zip(prefix, before, strict=True):
        assert torch.equal(a, b)
    prefix.ink[:, 0].zero_()
    compare(replay, px, r, maximum=17 - length, prefix=prefix)
    with pytest.raises(ValueError):
        replay.run(px, r, maximum=18 - length, prefix=prefix)


@torch.inference_mode()
def test_restrictions():
    w, px, r = writer()
    for bound, n, graph in [(12, 20, True), (10, 2, False), (16, 0, False), (16, 25, False)]:
        with pytest.raises(ValueError):
            Replay(w, bound, n, graph=graph)
    driver = Replay(w, 12, 16, graph=False)
    with pytest.raises(ValueError):
        driver.run(px, r, maximum=1)
    for kw in (
        dict(maximum=False),
        dict(maximum=17),
        dict(maximum=1, cache=False),
        dict(maximum=3, width=4097),
    ):
        with pytest.raises(ValueError):
            driver.run(px[:, :8], r[:, :8], **kw)
    with pytest.raises(ValueError):
        driver.run(px[:, :8], torch.full_like(r[:, :8], 16), maximum=2)
    w.train()
    with pytest.raises(ValueError):
        driver.run(px[:, :8], r[:, :8], maximum=8)
