import math
from types import SimpleNamespace as Box

import torch
import pytest

from equisymbol import first_mark as m, first_mark_visual as v, strip_author as pen


def small():
    # zero is stop, one is space. Letter five occurs only at a source address.
    book = Box(size=5, space=1)
    pieces = [(2,), (2, 2), (2, 3), (1, 2), (1, 3, 4), (1,), (1, 1, 2), (4,), ()]
    book.ids = (*range(len(pieces) - 1), m.END)
    book.actions = dict(zip(book.ids, pieces))
    book.starts = [m.group(a, book.space, book.size) for a in pieces]
    return book


def test_real_reserve_and_pair_odds():
    b = small()
    q = torch.arange(1, 10, dtype=torch.float64)
    q = q / q.sum()
    a = torch.tensor([0.1, 0.2, 0.3, 0.1, 0.1, 0.2], dtype=q.dtype)
    u = torch.tensor([0.2, 0.2, 0.3, 0.1, 0.1, 0.1], dtype=q.dtype)
    v0 = {0: 0.1, 2: 0.3, 4: 0.1, 7: 0.06, 8: 0.02}
    r = 1 - sum(v0.values())
    mass = [sum(y for g, y in zip(b.starts, q) if g == j) for j in b.starts]
    target = torch.stack(
        [r * y + y * v0.get(g, 0) / z for y, g, z in zip(q, b.starts, mass)]
    )
    log = torch.tensor([[2.0, 1.0]], dtype=q.dtype).log()
    out = m.Distribution(b, "cpu").combine(q.log()[None], a[None], u[None], log)
    assert out.remainder.item() == pytest.approx(r)
    torch.testing.assert_close(out.visual[0].exp(), target)
    torch.testing.assert_close(out.mixture[0].exp(), (2 * q + target) / 3)
    assert out.visual.exp().sum().item() == pytest.approx(1)
    assert (out.visual[0, 0] - out.visual[0, 1]).item() == pytest.approx(-math.log(2))
    # Moving mass inside a class costs exactly its divergence from the lift.
    x = target.clone()
    x[1] = x[1] + x[0]
    x[0] = 0

    def kl(p, q):
        return torch.special.xlogy(p, p / q).sum()

    torch.testing.assert_close(kl(x, q), kl(target, q) + kl(x, target))


def test_rare_but_visible():
    b = small()
    x = torch.tensor([[0] * 7 + [-1600, -850]], dtype=torch.bfloat16)
    eye = torch.tensor([[0.1, 0.04, 0.01, 0.01, 0.83, 0.01]])
    out = m.Distribution(b, "cpu").combine(x, eye, eye, torch.zeros((1, 2)))
    assert out.base[0, 7].exp().item() == 0
    assert out.visual[0].argmax().item() == 7
    assert torch.isfinite(out.visual).all()
    assert out.visual[0].exp().sum().item() == pytest.approx(1)


def test_alias_paths_update_odds():
    b = small()
    d = m.Distribution(b, "cpu")
    gen = torch.Generator().manual_seed(42)

    def row(n):
        return torch.rand((1, n), generator=gen, dtype=torch.double)

    totals = torch.zeros(3, dtype=torch.double)
    for path in ((0, 0, 8), (1, 8)):
        scores = torch.zeros_like(totals)
        for i in path:
            out = d.combine(row(9), row(6), row(6), scores[None, :2])
            scores += torch.stack(
                [x[0, i] for x in (out.base, out.visual, out.mixture)]
            )
        totals += scores.exp()
        assert (scores[:2].max() - scores[2]).item() <= math.log(2) + 1e-10
    torch.testing.assert_close(totals[:2].mean(), totals[2])


def test_an_invisible_control_is_never_a_stop():
    actions = m.compile_actions(
        (b"r", b" ", b" rr", b"r\xff", b"<|im_end|>"), ("r", " ")
    )
    assert actions == {0: (1,), 1: (2,), 2: (2, 1, 1), m.END: ()}
    with pytest.raises(ValueError):
        m.compile_actions((b"r",), ("r", "r", " "))


def test_space_conditioning_keeps_both_locations_and_the_reset():
    x = torch.tensor([[2, 1, 4, 0, 2, 1, 3]])
    d = torch.double
    zero = torch.zeros_like(x, dtype=d)
    a = torch.tensor([[0.1, 0.1, 0.1, 0.1, 0.1]], dtype=d)
    p = torch.tensor([[0.1, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0]], dtype=d)
    y = torch.tensor([2])
    s = v.condition(x, a, p, y)
    torch.testing.assert_close(s[0, [0, 4]], torch.tensor([1 / 6, 4 / 6], dtype=d))
    g, j = v.prediction(x, s, a, p, torch.tensor([0.6], dtype=d))
    b = v.visible(x, g, j, 5)
    # Half of the mass continues into the two spaces. A further .05
    # is drawn by the pigment head, with no associated source position.
    assert b[0, 1].item() == pytest.approx(0.55)
    after = v.condition(x, g, j, torch.tensor([1]))
    torch.testing.assert_close(
        after[0, [1, 5]], torch.tensor([0.1 / 0.55, 0.4 / 0.55], dtype=d)
    )
    assert v.condition(x, a, zero, y).sum() == 0


class Synthetic:
    def __init__(self):
        self.size = 5
        self.training = False
        self.carry = True

    def prepare(self, x, signal):
        return signal

    def scores(self, context, x, prefix):
        # Every row depends nontrivially on the observed history.
        def make(n):
            z = prefix.double().cumsum(1)[:, :, None]
            return torch.cos(z + torch.arange(n, dtype=torch.double) / 3)

        return (
            make(5),
            make(x.shape[1]).masked_fill(x[:, None, :] == 0, -torch.inf),
            make(2),
            None,
        )


def fixture(xs):
    return Box(
        x=torch.tensor([xs]),
        size=5,
        signal=torch.ones(1, len(xs), 1),
        bank=tuple(range(6)),
    )


def test_incremental_state_matches_exhaustive_history_and_cannot_see_the_future():
    w = Synthetic()
    a, b = fixture([2, 1, 4, 0, 2, 1, 3]), fixture([5, 0, 3, 4, 3])
    fore = v.Forecast(w, [a, b], 1)
    fore.next([(), ()])
    fore.next([(2, 1), (5 - 1,)])
    fore.next([(3, 4, 2), ()])
    fore.next([(), (2, 1, 2)])
    starts = fore.next([(), ()])
    for j, r in enumerate([a, b]):
        seq = fore.prefixes[j]
        alone = v.Forecast(w, [r], 1)
        before = alone.next([seq])
        for lhs, rhs in zip(starts, before):
            torch.testing.assert_close(lhs[j], rhs[0])
        torch.testing.assert_close(fore.post[j, : r.x.shape[1]], alone.post[0])
        # Compute all paths from independent (mass,address) state expansion.
        probs = {-1: 1.0}
        base = list(r.x[0].tolist())
        for t, k in enumerate((*seq, 1, 2)):
            pref = torch.tensor([(0, *seq, 1)])
            lg, slot, gt, _ = w.scores(None, r.x, pref)
            gen, jump, alpha = v.law.proposal(lg[:, t], slot[:, t], gt[:, t], True)
            gen, jump, rate = gen[0].tolist(), jump[0].tolist(), alpha.item()
            sums = [0.0] * 6
            states = {}
            for i, weight in probs.items():
                dest = i + 1
                carry = rate if 0 <= i < len(base) - 1 and base[dest] != 0 else 0
                for code, mass in enumerate(gen):
                    value = weight * (1 - carry) * mass
                    sums[code] += value
                    if code == k:
                        states[-1] = states.get(-1, 0) + value
                for u, (code, mass) in enumerate(zip(base, jump)):
                    value = weight * ((1 - carry) * mass + carry * (dest == u))
                    sums[code] += value
                    if code == k:
                        states[u] = states.get(u, 0) + value
            probs = {i: m / sums[k] for i, m in states.items()}
            if t >= len(seq):
                torch.testing.assert_close(
                    before[t - len(seq)][0], torch.tensor(sums, dtype=torch.double)
                )
    stable = fore.post.clone()
    assert fore.next([(), ()])[0].shape == (2, 6)
    assert torch.equal(fore.post, stable)


def test_no_paint_after_end_or_partial_strip_at_limit():
    b = small()
    b.cells_for = lambda ids: len(ids)
    z = (0.0, 0.0, 0.0, 1.0)
    assert pen.finish(b, [(1, *z)] * 96 + [(m.END, *z)]).stop == "eos"
    out = pen.finish(b, [(1, *z)] * 95 + [(0, *z), (1, *z)])
    assert (out.stop, out.surface) == ("cap", 96)
    with pytest.raises(ValueError):
        pen.finish(b, [(m.END, *z), (0, *z)])
    with pytest.raises(ValueError):
        pen.finish(b, [(0, *z)])
    with pytest.raises(ArithmeticError):
        pen.finish(b, [(m.END, float("nan"), -1.0, -2.0, 0.5)])
