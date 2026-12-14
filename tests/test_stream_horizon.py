"""Numerical and physical invariants of conditional visual answers."""

import numpy as np
import pytest
import torch
from radial.stream_folio import Folio, Glyph
from radial import stream_horizon as geom
from radial.stream_glance import Selector
from radial.stream_glance_reader import Reader
from radial.stream_scroll_reader import global_band, extended_view
from radial.stream_horizon_reader import Horizon, beyond, draw
from radial.stream_image_pointer import joint
from radial.stream_visual_quotation import blank_question
from radial.stream_unlabelled_reader import Input
from research.train_stream_horizon import mass, objective


def source(n):
    return Folio(
        tuple(
            Glyph(1, 2, bytes([i % 240]) * 3 + b"\xff" + bytes([255, 255, 255, 255]), text="x", line=2)
            for i in range(n)
        )
    )


def dense(f, h):
    a = torch.tensor(f, dtype=torch.float64)
    n = len(a)
    d = torch.arange(n)[None, :] - torch.arange(n)[:, None]
    prior = torch.tensor(
        [h[k] if k < 96 else h[95] + np.log(96 / (k + 1)) for k in range(n)], dtype=torch.float64
    )
    scores = a[:, 2:34] @ a[:, 34:].T / (32**0.5) + a[None, :, 1] + prior[d.clamp_min(0)]
    return a[:, 0].log_softmax(0)[:, None] + scores.masked_fill(d < 0, -torch.inf).log_softmax(1)


@pytest.mark.parametrize("n", [1, 2, 4, 5, 31, 96, 97, 100, 392, 993])
def test_adaptive(n):
    r = np.random.default_rng(621 + n)
    for _ in range(4):
        h = r.normal(size=96)
        f = r.normal(size=(n, 66))
        mat = dense(f, h)
        assert np.isclose(mat.exp().sum(), 1, atol=1e-13, rtol=0)
        i, j = divmod(mat.argmax().item(), n)
        fast = geom.solve(f, h)
        full = geom.solve(f, h, exhaust=True)
        assert (
            fast.winner == full.winner
            and fast.greedy == full.greedy
            and fast.first_four == full.first_four
        )
        assert fast.winner.span == geom.Span(i, j - i + 1) and fast.rows <= n
        assert abs(fast.winner.log_probability - mat.max().item()) < 1e-12
        assert full.rows == n and full.evaluated == n * (n + 1) // 2
        assert full.processed >= full.evaluated


def test_hidden_rare_winner_and_ties():
    f = np.zeros((10, 66))
    h = np.zeros(96)
    matched = geom.solve(f, h)
    assert matched.rows == 10 and matched.winner.span == geom.Span(9, 1)
    assert matched.first_four.span == geom.Span(3, 1) and matched.greedy.span == geom.Span(0, 1)
    # Exactly equal floating bound at the frontier. Dropping the last
    # possible start would omit a tied winner.
    f[:, 1] = -2000
    f[-1, 1] = 0
    tied = geom.solve(f, h)
    assert tied.rows == 10 and tied.winner.span == geom.Span(0, 10)
    f[0, 0] = 100
    f[:, 1] = 0
    short = geom.solve(f, h)
    assert short.rows == 4 and short.winner.span == geom.Span(0, 1)


@pytest.mark.parametrize("length", [97, 1079])
def test_fully_new_length(length):
    f = np.zeros((length, 66))
    f[0, 0] = 80
    f[-1, 1] = 80
    fast = geom.solve(f, np.zeros(96))
    page = source(length)
    out = draw(page, fast)
    assert out.span == geom.Span(0, length)
    assert out.visual == page.strip_labels()
    assert Folio.join(out.visual.pages()) == out.visual
    assert fast.rows == 4 and fast.next_bound < fast.winner.log_probability


def test_packets():
    rng = np.random.default_rng(1623)
    for s, n in [(0, 1), (0, 64**3), (64**3 - 1, 1), (8193, 9707), (2, 5)]:
        span = geom.Span(s, n)
        b = span.pack()
        assert len(b) == 96 and np.unpackbits(np.frombuffer(b, np.uint8)).sum() == 384
        assert geom.Span.receive(b) == (span, (0,) * 6)
        bits = np.unpackbits(np.frombuffer(b, np.uint8)).reshape(6, 128)
        for x in bits:
            x[rng.choice(128, 31, False)] ^= 1
        assert geom.Span.receive(np.packbits(bits).tobytes()) == (span, (31,) * 6)
    with pytest.raises(ValueError):
        geom.Span.receive(bytes(96))
    for left, w in [(True, 1), (1, 0), (-1, 5), (64**3 - 1, 2), (1, 1.5)]:
        with pytest.raises(ValueError):
            geom.Span(left, w)


def test_mass_repeated_padded_and_wide():
    torch.manual_seed(19)
    features = torch.randn(2, 132, 66, dtype=torch.float64, requires_grad=True)
    head = torch.randn(96, dtype=torch.float64, requires_grad=True)
    starts = torch.tensor([[3, 3, 5, 115], [9, 19, -1, -1]])
    ends = torch.tensor([[5, 128, 127, 130], [9, 19, -1, -1]])
    sizes = torch.tensor([[3, 128], [9, 11]])
    log, a = mass(features, head, sizes, starts, ends)
    targets = []
    for b, (q, p) in enumerate(sizes.tolist()):
        f = features[b, q : q + p]
        prior = (
            torch.cat((head, head[-1] + (96 / torch.arange(97, p + 1, dtype=torch.float64)).log()))
            if p > 96
            else head
        )
        rows = []
        for i, j in zip(starts[b], ends[b]):
            if i < 0:
                continue
            left = int(i) - q
            right = int(j) - q
            z = (f[left, 2:34] @ f[left:, 34:].T) / (32**0.5) + f[left:, 1] + prior[: p - left]
            rows.append(f[:, 0].log_softmax(0)[left] + z.log_softmax(0)[right - left])
        targets.append(torch.stack(rows).logsumexp(0))
    reference = torch.stack(targets)
    torch.testing.assert_close(log, reference, atol=1e-13, rtol=0)
    grads = torch.autograd.grad(log.sum(), (features, head))
    exact = torch.autograd.grad(reference.sum(), (features, head))
    for x, y in zip(grads, exact):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-13)
    assert not grads[0][1, 20:].any() and not grads[0][0, :3].any() and grads[1][-1] != 0
    assert (a[0, :3] == -torch.inf).all()


@pytest.mark.parametrize(
    "i,j", [([0], [1]), ([2, 2], [2, 2]), ([2, -1, 3], [2, -1, 3]), ([2], [6]), ([2], [-1])]
)
def test_bad_labels(i, j):
    with pytest.raises((RuntimeError, ValueError)):
        mass(
            torch.zeros(1, 7, 66),
            torch.zeros(96),
            torch.tensor([[2, 4]]),
            torch.tensor([i]),
            torch.tensor([j]),
        )


def test_real_network_and_matching_trunk():
    torch.manual_seed(767)
    raw = Selector("shift").eval().requires_grad_(False)
    net = Horizon(Reader(raw))
    q = source(11)
    with torch.inference_mode():
        for n in (57, 949, 950, 1121):
            p = source(n)
            view = extended_view(net.reader, q, p.cells)
            for erased in (False, True):
                if erased:
                    view = Input(blank_question(view.page), view.bank)
                h = beyond(raw, view, len(q))
                if n <= 949:
                    observed = raw.states(view.page, view.bank)
                    torch.testing.assert_close(h, observed, atol=0, rtol=0)
                f = net.measure(q, p, erased=erased)
                assert np.array_equal(f, raw.ends(h)[0, len(q) :].numpy())
                assert (
                    net.predict(q, p, erased=erased).visual
                    == net.predict(q, p, erased=erased, exhaust=True).visual
                )
                a, b, u, v = raw.ends(h).split([1, 1, 32, 32], -1)
                old = joint(
                    a[..., 0], b[..., 0], u, v, raw.length, view.page.sizes[:, 0], view.page.sizes.sum(1)
                )
                assert np.array_equal(
                    old.reshape(-1, 96)[len(q) :].numpy(), global_band(raw, view, len(q))
                )


def test_update_all_trainables():
    p = source(131)
    q = source(7)
    obs = Reader(Selector("shift").eval().requires_grad_(False)).observe([(q, p), (q, p)])
    page = type(obs.page)(*(v.clone() if v is not None else None for v in obs.page))
    net = Selector("shift")
    answer = torch.tensor([[7 * 96, 12 * 96 + 8, -1]] * 2)
    loss, s = objective(net, page, obs.bank.clone(), answer, True)
    loss.backward()
    assert loss > 0 and s[1] == 2 and s[4] == 1
    assert all(v.grad is not None and v.grad.isfinite().all() for v in net.parameters())
