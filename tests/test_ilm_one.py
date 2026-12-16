from math import exp, log
from itertools import product

import numpy as np
import pytest
import torch

from equisymbol import one_law as law
from equisymbol.one import Single
from radial import glyph_law, stream_visible_reply as net
from radial import stream_visible_steps as motion, stream_written_page as native
from radial.stream_folio import Glyph, Folio


def small_bank():
    return law.Bank([bytes([k]) * 256 for k in (47, 83)])


def mark(color=31):
    return Glyph(1, 1, bytes([color, 0, 0, 255]))


def distribution(bank, source, draws, starts, singles, controls, table, **options):
    def close(routes):
        return [log(table[r.origin, r.index]) for r in routes]

    return law.decide(
        bank, source, np.log(draws), np.log(starts), np.log(singles), np.log(controls), close, **options
    )


def test_mass_pooling_depends_on_feedback():
    bank = small_bank()
    x = native.square(bank.tiles[0])
    a = mark()
    source = ((1, a), (3, a), (5, x))
    post = distribution(
        bank,
        source,
        [0.21, 0.28],
        [0.13, 0.12, 0.18],
        [0.12, 0.12, 0.14],
        [0.05, 0.02, 0.01],
        {("lift", 1): 0.97, ("lift", 5): 0.2, ("draw", 0): 0.1, ("draw", 1): 0.5},
    )
    assert post.individual.image == native.square(bank.tiles[1])
    assert post.single.image == post.prefix.image == x
    assert post.single.mass == pytest.approx(0.35)
    assert post.prefix.mass == pytest.approx(0.39)
    assert post.answer == a
    assert post.completed.mass == pytest.approx(0.24 * 0.97)
    assert post.completed.routes == 2 and post.completed.route == law.Route("lift", 1)
    assert post.aliases == 2 and post.cross_kind == 1 and post.tested_routes == 4
    assert not post.unrestricted
    # A drawing and a lifted square have identical RGBA, but closing after
    # the lifted version changes the answer.
    other = distribution(
        bank,
        source,
        [0.21, 0.28],
        [0.13, 0.12, 0.18],
        [0.12, 0.12, 0.14],
        [0.05, 0.02, 0.01],
        {("lift", 1): 0.97, ("lift", 5): 0.95, ("draw", 0): 0.65, ("draw", 1): 0.5},
    )
    assert other.answer == x
    assert other.completed.mass == pytest.approx(0.14 * 0.95 + 0.21 * 0.65)


def test_known_full_mode_and_frontier():
    bank = small_bank()
    x = native.square(bank.tiles[0])
    post = distribution(
        bank,
        ((0, x), (2, x)),
        [0.50, 0.1],
        [0.15, 0.15],
        [0.15, 0.15],
        [0.05, 0.03, 0.02],
        {("draw", 0): 0.9, ("lift", 0): 0.9},
        block=1,
        limit=1,
    )
    assert post.inspected == 1 and post.tested_routes == 2
    assert post.unrestricted and post.answer == x
    assert post.completed.mass == pytest.approx(0.72)
    assert exp(post.unrestricted_rival) == pytest.approx(0.1)
    # Long lifts may start at a different source despite low single-cell probability.
    incomplete = distribution(
        bank,
        ((0, mark()),),
        [0.21, 0.1],
        [0.64],
        [0.04],
        [0.02, 0.02, 0.01],
        {("draw", 0): 0.9},
        block=1,
        limit=1,
    )
    assert incomplete.answer == x and not incomplete.unrestricted
    assert exp(incomplete.unrestricted_rival) == pytest.approx(0.64)
    assert incomplete.prefix.image == mark()
    empty = distribution(bank, (), [0.27, 0.12], [], [], [0.55, 0.05, 0.01], {("draw", 0): 0.9}, limit=1)
    assert empty.answer == x and not empty.unrestricted


def test_legal_abstention_and_ties():
    bank = small_bank()
    table = {("draw", 0): 0.2, ("draw", 1): 0.99}
    # The second picture could win but was not examined.
    partial = distribution(bank, (), [0.5, 0.4], [], [], [0.05, 0.03, 0.02], table, limit=1)
    assert partial.answer is None and not partial.unrestricted
    assert partial.leading.route == law.Route("draw", 0)
    full = distribution(bank, (), [0.5, 0.4], [], [], [0.05, 0.03, 0.02], table)
    assert full.completed.route == law.Route("draw", 1)
    two = distribution(
        bank, (), [0.45, 0.45], [], [], [0.05, 0.03, 0.02], {("draw", 0): 0.99, ("draw", 1): 0.99}
    )
    assert two.answer is None and two.prefix.route.index == two.leading.route.index == 0
    under = law.decide(
        bank, (), np.log([0.5, 0.4]), [], [], np.log([0.05, 0.03, 0.02]), lambda r: (-840.0, -810.0)
    )
    assert under.completed.route.index == 1 and under.completed.mass == 0
    assert under.completed.logp == pytest.approx(-810.0 + log(0.4))


def test_fail_closed():
    bank = small_bank()
    with pytest.raises(ValueError):
        law.Bank([bank.tiles[0], bank.tiles[0]])
    with pytest.raises(ValueError):
        law.Bank([b"\x00"])
    args = (bank, (), [0.6, 0.3], [], [], [0.04, 0.03, 0.03], {("draw", 0): 0.3, ("draw", 1): 0.5})
    for kw in [dict(limit=True), dict(limit=0), dict(block=9), dict(margin=-1.0)]:
        with pytest.raises(ValueError):
            distribution(*args, **kw)
    with pytest.raises(ArithmeticError):
        distribution(bank, (), [0.6, 0.6], [], [], [0.04, 0.03, 0.03], {})
    with pytest.raises(ArithmeticError):
        distribution(bank, ((0, mark()),), [0.2, 0.5], [0.2], [0.3], [0.05, 0.03, 0.02], {})
    with pytest.raises(ArithmeticError):
        distribution(
            bank, (), [0.6, 0.3], [], [], [0.04, 0.03, 0.03], {("draw", 0): 1.1, ("draw", 1): 0.5}
        )


def test_surface_keys_preserve_geometry_and_alpha():
    raw = bytes(range(256))
    img = native.square(raw)
    assert law.paper(img) == raw and law.square(raw) == img
    assert law.key(Glyph(32, 8, img.rgba)) != law.key(img)
    assert law.paper(Glyph(32, 8, img.rgba)) is None
    for c in (0, 1, 2, 3):
        rgba = bytearray(img.rgba)
        rgba[c] -= 1
        assert law.paper(Glyph(16, 16, bytes(rgba))) is None


def test_exhaustive_stopped_replies():
    bank = small_bank()
    a, b = [native.square(x) for x in bank.tiles]
    c = mark()
    source = ((0, a), (1, c), (2, c))
    # Enumerate all legal first actions, including multi-cell copies and
    # controls. After a single-cell first action either stop or print b.
    points = 0
    for wa, wb, wac, ea, eb, ec in product((1, 8), repeat=6):
        weights = np.asarray([wa, wb, 1, 2, 4, wac, 1, 1, 2], float)
        weights /= weights.sum()
        za, zb, zc = ea / 10, eb / 10, ec / 10
        terms = {}

        def add(surface, w):
            terms[surface] = terms.get(surface, 0.0) + w

        for i, (cell, r) in enumerate(((a, za), (b, zb), (a, 0.3), (c, zc), (c, zc))):
            add((cell,), weights[i] * r)
            add((cell, b), weights[i] * (1 - r))
        add((a, c), weights[5])
        add((), weights[6])
        add(("lookup",), weights[7])
        add(("field",), weights[8])
        assert sum(terms.values()) == pytest.approx(1.0)
        for limit in (1, 2, 3):
            got = distribution(
                bank,
                source,
                weights[:2],
                [weights[2] + weights[5], *weights[3:5]],
                weights[2:5],
                weights[6:],
                {("draw", 0): za, ("draw", 1): zb, ("lift", 0): 0.3, ("lift", 1): zc},
                block=1,
                limit=limit,
            )
            if got.answer is not None:
                assert got.completed.mass == pytest.approx(max(terms[x,] for x in (a, b, c)))
                assert got.completed.mass == pytest.approx(terms[got.answer,])
                omitted = max(v for k, v in terms.items() if k != (got.answer,))
                assert omitted <= exp(got.unrestricted_rival) + 1e-14
                if got.unrestricted:
                    assert terms[got.answer,] > omitted
                    points += 1
    assert points > 0


def neural(kind=glyph_law.Shared):
    torch.manual_seed(514)
    cfg = net.Configuration(
        page=net.Page(channels=12, heads=2, hidden=56, depth=1, groups=12),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=2,
        groups=24,
        distance=8,
    )
    bank = torch.randint(256, (515, 256), dtype=torch.uint8)
    model = net.Writer(cfg, canvas=kind(bank)).eval()
    pen = Single(native.Writer(torch.nn.Identity().eval(), model))
    first = native.square(bank[0].numpy())
    visible = native.Page.query(Folio((first, mark())), passage=Folio((first, mark())))
    row = torch.tensor([[*visible.roles, net.SOURCE_PAD, net.SOURCE_PAD]])
    v = torch.zeros((1, row.size(1), 384))
    v[0, row[0] == net.CELL] = torch.rand(2, 384).repeat(2, 1)
    # The camera stamp is deliberately distinct from the raw drawing.
    return pen, visible, native.View(v, row)


@pytest.mark.parametrize("kind", [glyph_law.Shared, glyph_law.Dense])
@torch.inference_mode()
def test_real_decoder_halt_after_each_physical_route(kind):
    pen, page, obs = neural(kind)
    model = pen.writer.model
    d, record = pen.measured(page, obs, audit=True)
    assert d.cross_kind == 1 and d.aliases == 2 and d.outcomes == 516
    mem = model.encode(*obs)
    start = motion.fresh(1, pen.device)
    h, _ = model.decode(mem, start)
    action = model.verbs(mem, h)[0, 0].double().log_softmax(-1)
    hand = model.paint.log_distribution(model.stroke(h[:, 0]))[0]
    assert record.draw == pytest.approx((hand.double() + action[net.DRAW]).numpy(), abs=2e-5)
    assert record.control == pytest.approx(action[[net.HALT, net.FIND, net.BREAK]].numpy())
    positions = mem.cells[0].nonzero().flatten().tolist()
    starts = model.starts(mem, h)[0, 0].double().log_softmax(-1)
    for j, i in enumerate(positions):
        end = model.stops(mem, h, torch.tensor([[i]]))[0, 0].double().log_softmax(-1)
        assert record.start[j] == pytest.approx((action[net.LIFT] + starts[i]).item())
        assert record.single[j] == pytest.approx(record.start[j] + end[i].item(), abs=1e-6)
    stamps = (obs.pixels[..., 128:] * 255).round().byte()
    verified = {}
    for batch in record.stops:
        for r, logp in batch:
            i = r.index
            lift = r.origin == "lift"
            final = torch.tensor([[i if lift else 0]])
            ink = model.paint.bank[0 if lift else i][None, None, :]
            verb = torch.tensor([[net.LIFT if lift else net.DRAW]])
            show = net.display(stamps, ink, verb, final, final)
            nxt, _ = model.decode(mem, motion.append(start, show))
            true = model.verbs(mem, nxt)[0, -1].double().log_softmax(-1)[net.HALT]
            assert logp == pytest.approx(true.item(), abs=1e-6)
            verified[r] = logp
    assert len(verified) == d.tested_routes
    # Duplicate cells share a stop only within a route type.
    assert law.Route("lift", positions[0]) in verified
    assert law.Route("lift", positions[2]) not in verified
    assert abs(verified[law.Route("lift", positions[0])] - verified[law.Route("draw", 0)]) > 1e-5
    assert d.completed is not None and d.answer in page.cells.cells
    expected = 0.0
    for j, i in enumerate(positions):
        if page.positions[i] == d.answer:
            expected += exp(record.single[j] + verified[law.Route("lift", positions[j % 2])])
    if d.answer == page.positions[positions[0]]:
        expected += exp(record.draw[0] + verified[law.Route("draw", 0)])
    assert d.completed.mass == pytest.approx(expected, abs=1e-8)


@torch.inference_mode()
def test_source_invariants():
    pen, page, obs = neural()
    with pytest.raises(TypeError):
        pen("query")
    roles = obs.roles.clone()
    roles[0, -1] = 1
    with pytest.raises(ValueError, match="role"):
        pen.measured(page, native.View(obs.pixels, roles))
    px = obs.pixels.clone()
    first = page.roles.index(net.CELL)
    px[0, first, 128:] = 0
    with pytest.raises(ValueError, match="feedback"):
        pen.measured(page, native.View(px, obs.roles))
    with pytest.raises(ValueError):
        pen.measured(page, native.View(px, obs.roles[:, :-1]))
    blank = native.Page((1, 2))
    blank_obs = native.View(
        torch.zeros(1, 4, 384), torch.tensor([[1, 2, net.SOURCE_PAD, net.SOURCE_PAD]])
    )
    d, logp = pen.measured(blank, blank_obs, limit=4, audit=True)
    assert d.leading.route.origin == "draw" and not d.aliases
    assert len(logp.single) == len(logp.start) == 0
    assert np.exp(logp.control).sum() + np.exp(logp.draw).sum() == pytest.approx(1.0)
    assert d.inspected == 4
    pen.writer.model.train()
    with pytest.raises(ValueError):
        pen.measured(page, obs)


@torch.inference_mode()
def test_pipeline_calls_camera_without_spelling(monkeypatch):
    from types import SimpleNamespace as ns

    pen, page, obs = neural()
    calls = []

    def camera(eye, pages, device):
        assert pages == [page]
        return obs

    def prepare(*parts):
        calls.append(parts)
        return ns(working=ns(visual=Folio(tuple(page.cells.cells[:2]))))

    monkeypatch.setattr(native, "observe", camera)
    interface = Single(ns(writer=ns(writer=pen.writer), prepare=prepare))
    result = interface("one", mark(), source=b"picture")
    assert result == pen.measured(page, obs)
    assert calls == [("one", mark()), (b"picture",)]
