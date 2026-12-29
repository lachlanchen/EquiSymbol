import numpy as np
import torch

from equisymbol.reading_on import navigation as n
from research.reading_navigation import course as k, lessons as lsn, fixture


def test_loss_and_gradient():
    for strength in [0.0, 0.25]:
        result = fixture.check(strength)
        assert result["gradient"] < 1e-12 and result["total"] < 1e-12


def test_best_route_is_not_always_on_highest_mass_window():
    # Uniform intervals. The longer leading passage splits its mass six ways.
    x = torch.zeros(1, 2, 3)
    p = n.energy(x, x, torch.zeros(3), torch.tensor([[3, 1]]))
    page, a, b, c, m = n.best_route(torch.tensor([[0.6, 0.4]]).log(), p)
    assert (page, a, b, c) == (0, 1, 0, 1)
    torch.testing.assert_close(m.exp(), torch.tensor([0.4]))
    assert p.exp()[0, 0].count_nonzero() == 6


def test_pack_masks_and_alignment():
    addresses = {"x" * 12: (1, 0, 0), "zz" + "x" * 12: (1, 1, 0)}
    choices = [(key, 2) for key in addresses]
    rows = np.array([lsn.pack("Y", "xx", addresses, choices, 1, 0)], dtype=lsn.TABLE)
    w, x, lens, q, y, ny, mask, score, valid, sizes = k.assemble(rows, [0], "cpu")
    assert (
        x.shape == (4, 24)
        and w == 14
        and valid.tolist() == [[True, True, False, False]]
    )
    assert mask.sum() == 22 and not mask[0, 1, 1] and mask[0, 1, 2]
    assert lens.tolist() == [16, 18, 16, 16] and q.tolist() == [1] * 4
    assert ny[0] == 2 and score.sum() == 4 and torch.all(x[:, 1] == ord("Y"))
    assert torch.all(x[:, 2] == 0) and torch.all(x[0, 3:15] == ord("x"))
    assert torch.all(x[0, 15:] == 0) and torch.all(x[1, 3:5] == ord("z"))


def test_ties_use_earlier_start_then_shorter():
    x = torch.zeros(2, 3)
    logs = n.energy(x, x, torch.zeros(4), torch.tensor([3, 3]))
    assert tuple(map(int, n.best_route(torch.zeros(2), logs)[:4])) == (0, 0, 0, 1)


def test_long_and_short_questions_in_the_same_bucket():
    p = "字" * 224
    r = lsn.pack("文" * 80, "字", {p: (1, 2, 3)}, [(p, 1), (p, 1)], 0, 0)
    t = lsn.pack("文" * 3, "字", {p: (1, 2, 3)}, [(p, 1), (p, 1)], 0, 1)
    _, x, n, q, *_ = k.assemble(np.array([r, t], dtype=lsn.TABLE), [0, 1], "cpu")
    assert n[4] == 230 and q[4] == 3 and x.shape == (8, 312)
    assert torch.all(x[4, 5:229] == ord("字")) and torch.all(x[4, 229:] == 0)


def test_upper_blocks_have_gradients_and_earlier_features_agree():
    from equisymbol.ink_span import context
    from equisymbol.reading_on import model

    lang = context.Reader(4, depth=0)
    lang.reader.body = torch.nn.ModuleList([TinyBlock() for _ in range(11)])
    net = n.Navigator(lang)
    x = torch.tensor([[0, 1, 0, 2, 3, 0, 0]])
    args = torch.randn(4, 768), x, torch.tensor([6]), torch.tensor([1])
    values, score = net.encode(*args)
    expected = model.features(lang, *args)
    assert torch.equal(values, expected[2]) and torch.equal(score, expected[3])
    score.square().sum().backward()
    assert all(
        (layer.scale.grad is not None) == (i >= 6)
        for i, layer in enumerate(lang.reader.body)
    )


class TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(768))

    def forward(self, x, mask):
        return x * self.scale


def test_all_three_reductions_agree():
    from equisymbol.reading_on.routes import Scores, select
    from research.reading_navigation.seal import recompute

    rng = np.random.default_rng(312029)
    for count in (1, 2, 33, 97):
        z = rng.standard_normal((count, 449)).astype(np.float32)
        lengths = rng.standard_normal(48).astype(np.float32)
        widths = rng.integers(1, 225, size=count)
        p, a, b, r, w = map(
            torch.from_numpy, (z[:, 0], z[:, 1:225], z[:, 225:], lengths, widths)
        )
        page, address, start, stop, mass = n.best_route(
            torch.log_softmax(p.double(), -1),
            n.energy(a.double(), b.double(), r.double(), w),
        )
        answer = select(Scores(z[:, 0], z[:, 1:225], z[:, 225:], lengths, widths))
        assert [answer[k] for k in ("evidence", "window", "start", "end")] == [
            page,
            address,
            start,
            stop,
        ]
        assert abs(answer["log_joint"] - float(mass)) < 1e-12
        assert recompute(z, lengths, widths, answer) < 1e-12


def test_sealed_grades_use_closed_answers_and_same_subjects(monkeypatch):
    from research.reading_navigation import grade as g, recount as recount

    monkeypatch.setattr(g, "DRAWS", 10000)
    assert g.match("行", ["行", "走"], "行", "cap")["exact"] == 0
    assert g.match("行", ["行", "走"], "走", "interval")["any"] == 1
    cases = []
    for j in range(10):
        f = j % 3
        grades = {
            k: g.match("aa", ["aa", "bbb"], "aa" if f == i % 3 else "a", "interval")
            for i, k in enumerate(g.ALL)
        }
        cases.append(dict(values=grades, coverage=dict(in_window=1, any_window=1)))
    summary = dict(**g.overview(cases), paired=g.contrast(cases))
    errors = recount.verify(summary, cases)
    assert max(errors) < 1e-12
    assert not g.decide(summary)["eligible"]


def test_variable_shapes_serve_through_physical_encoder():
    from equisymbol.reading_on import routes, canvas
    from equisymbol.ink_span import context
    from types import SimpleNamespace

    language = context.Reader(3, depth=0)
    model = n.Navigator(language)
    room = canvas.Room(
        SimpleNamespace(language=language),
        None,
        torch.randn(4, 768),
        {bytes([v]) * 128: v for v in range(1, 4)},
    )
    glyph = bytes([1]) * 128
    set1 = [glyph * 220, glyph * 13, glyph * 22]
    answer, matrix = routes.read(room, model, set1, glyph * 3, batch=2)
    assert matrix.sizes.tolist() == [220, 13, 22]
    assert 0 <= answer["start"] < answer["end"] <= matrix.sizes[answer["window"]]
