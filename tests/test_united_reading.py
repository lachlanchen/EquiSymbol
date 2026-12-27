"""Compare to enumerating every possible interval and panel."""

import math
import pytest
import torch
from research.united_reading import transfer as tr
from research.united_reading.screen import check


@pytest.mark.parametrize("cap", [1, 2, 4, 7, 128])
def test_projection(cap):
    rng = torch.Generator().manual_seed(651 + cap)
    z = torch.randn((4, 7, 2), generator=rng, dtype=torch.float64)
    z[0].fill_(0.0)
    x = torch.randn(z.shape, generator=rng, dtype=z.dtype).requires_grad_(True)
    valid = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1],
            [0, 0, 1, 0, 1, 1, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 1, 0, 1],
        ],
        dtype=torch.bool,
    )
    gold = tr.marginals(z, valid, cap=cap)
    assert not gold.requires_grad
    assert (gold[~valid] == 0).all()
    torch.testing.assert_close(gold.sum(1), torch.ones((4, 2), dtype=z.dtype))
    comp = tr.crops(x.masked_fill(~valid[..., None], -torch.inf), gold, valid, cap=cap)
    costs = []
    for b, sites in enumerate(valid):
        t, v = [], []
        for i in range(7):
            for j in range(i, min(i + cap, 7)):
                if sites[i] and sites[j]:
                    t.append((z[b, i, 0] + z[b, j, 1]) / 2)
                    v.append((x[b, i, 0] + x[b, j, 1]) / 2)
        costs.append(-(torch.stack(t).softmax(0) * torch.stack(v).log_softmax(0)).sum())
    full = torch.stack(costs)
    torch.testing.assert_close(full, comp, rtol=1e-12, atol=2e-14)
    grad1 = torch.autograd.grad(full.sum(), x)[0]
    grad2 = torch.autograd.grad(comp.sum(), x)[0]
    torch.testing.assert_close(grad1, grad2, rtol=1e-12, atol=2e-14)
    assert (grad2[~valid] == 0).all()


def test_choice_is_diagonal_case():
    valid = torch.tensor([[True, True, False], [True, True, True]])
    a = torch.tensor(
        [[[0.0, 3.0], [2.0, 1.0], [7.0, 6.0]], [[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]]],
        dtype=torch.float64,
    )
    b = a.roll(1, 1).requires_grad_(True)
    zero = tr.panels(
        b.sum(2).masked_fill(~valid, -torch.inf),
        a.sum(2).masked_fill(~valid, -torch.inf),
    )
    t = tr.marginals(a, valid, cap=1)
    one = tr.crops(b, t, valid, cap=1)
    torch.testing.assert_close(zero, one)
    torch.testing.assert_close(
        torch.autograd.grad(zero.sum(), b)[0], torch.autograd.grad(one.sum(), b)[0]
    )


def test_equal_endpoint_bets_do_not_identify_the_winner():
    # All four possible crops are in order: starts at 0,1 end at 2,3.
    a = torch.tensor([[5, 1], [0, 4]])
    b = torch.tensor([[1, 5], [4, 0]])
    assert all(torch.equal(a.sum(i), b.sum(i)) for i in (0, 1))
    assert int(a.argmax()) == 0 and int(b.argmax()) == 1


def test_projecting_other_layouts_preserves_exact_hidden_span():
    raw = [[1, 2, 1, 2], [33, 7, 4, 9, 1], [100, 3, 1, 1], [10, 22, 4, 9, 1]]
    rng = torch.Generator().manual_seed(890)
    bank = torch.ones((sum(map(sum, raw)), 3))
    y, count = tr.hide_options(bank, raw, rng)
    v = torch.zeros((len(raw), 145), dtype=torch.bool)
    for i, r in enumerate(raw):
        v[i, 2 + r[1] : 2 + r[1] + r[0]] = True
    z, ct = tr.hide_span(torch.ones((len(raw), 145, 3)), v, rng.manual_seed(890))
    assert count == ct == sum(math.ceil(r[0] / 5) for r in raw)
    assert z[~v].min() == 1
    for j, part in enumerate(y.split(list(map(sum, raw)))):
        n = raw[j][0]
        assert part[n:].min() == 1 and torch.equal(part[:n], z[j][v[j]])
        missing = torch.nonzero(part[:, 0] == 0).flatten()
        assert int(missing[-1] - missing[0] + 1) == len(missing) == math.ceil(n / 5)


def test_merge():
    from fractions import Fraction

    for a, b in [(3, 2), (1, 34), (35, 2), (2, 2), (3777, 2465)]:
        expect = sorted(
            [(Fraction(i + 1, a), 0, "span") for i in range(a)]
            + [(Fraction(i + 1, b), 1, "option") for i in range(b)]
        )
        assert list(tr.mixed_order(a, b)) == [x[-1] for x in expect]


def test_cross_screen_uses_passage_and_both_questions():
    rows = [dict(fields=["正文" + "字" * 64, "原 问题", "对", "错"])]
    pages = [
        dict(corpus="toy", i=i, passage=p, queries=["重写", q])
        for i, (p, q) in enumerate(
            [
                ("正文" + "字" * 64, "无"),
                ("别文", "原问题"),
                ("别文" + "字" * 64, "无"),
                ("新句" + "字" * 63, "无"),
            ]
        )
    ]
    assert [r["flags"] for r in check(pages, rows)] == [
        ["passage", "window"],
        ["question"],
        ["window"],
        [],
    ]


def test_two_full_backward_paths_preserve_primary_dropout():
    from copy import deepcopy
    import warnings

    from equisymbol.ink_span import context
    from equisymbol.branches.network import plan
    from research.united_reading import fit
    from research.whole_intervals.events import regularize
    from research.ink_span.fit import pack

    rng = torch.Generator().manual_seed(2)
    teacher = context.Reader(8, depth=1).eval().requires_grad_(False)
    student = deepcopy(teacher).requires_grad_(True).train()
    hooks = regularize(student.reader)
    g = pack(torch.tensor([[0, 0, 0, 3, 4, 1, 2], [1, 0, 7, 3, 4, 1, 2]]), 11, rng)
    valid = torch.tensor([[[1, 2], [2, 2]], [[1, 2], [-1, -1]]])
    rival = torch.tensor([[[0, 0]], [[-1, -1]]])
    x = torch.randn(2, 11, 768, generator=rng)
    widths = [[4, 1, 1, 1], [6, 1, 1, 2, 1]]
    layout = plan(widths, "full")
    y = torch.randn(layout.cells, 768, generator=rng)
    draws, grads = [], []
    for frozen in [None, teacher]:
        student.zero_grad(set_to_none=True)
        torch.manual_seed(42)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="User provided device_type of 'cuda'.*"
            )
            a = fit.motion(frozen, student, x, g, torch.arange(2), [valid, rival], rng)
            b = fit.panels(
                frozen, student, y, layout, torch.tensor([1, 2]), widths, 2, rng
            )
        draws.append(torch.get_rng_state())
        grads.append(student.reader.ends.weight.grad.detach().clone())
        assert student.reader.training and all(
            torch.isfinite(z).all() for z in (a, b, grads[-1])
        )
        if frozen is None:
            assert a[1] == b[1] == a[3] == b[3] == 0
            baseline = (a[0], b[0])
        else:
            assert a[1] > 0 and b[1] > 0 and a[3] == 2 and b[3] == 3
            assert (a[0], b[0]) == baseline
    assert torch.equal(*draws)
    assert not torch.equal(*grads)
    for hook in hooks:
        hook.remove()


def test_complete_article_resampling_with_unequal_group_sizes():
    from research.united_reading.grade import paired
    from research.united_reading.recount import verify

    vec = {"a": [0, 1, 1, 1, 0, 1], "b": [0, 1, 0, 1, 1, 0], "c": [1, 1, 1, 1, 1, 1]}
    groups = ["p", "q", "p", "r", "q", "q"]
    cases = [(g, {k: v[i] for k, v in vec.items()}) for i, g in enumerate(groups)]
    pairs = paired(groups, vec, [("a", "b"), ("c", "a")])
    section = dict(paired=pairs, arms={k: dict(solved=sum(y)) for k, y in vec.items()})
    assert verify(section, cases, 20270111) == 2 and pairs["a-b"]["groups"] == 3
    assert pairs["a-b"]["delta"] == 1 / 6
    pairs["a-b"]["gains"] -= 1
    with pytest.raises(AssertionError):
        verify(section, cases, 20270111)


def test_one_eye_autodetect_without_text():
    from equisymbol.united import layout, Reader
    from equisymbol.branches import forms
    from equisymbol.ink_span import answer
    from research.united_reading.seal import independent_route
    from research.ink_span import sheets
    from research.ink_span.study import STYLES

    class NoWeights:
        def read(self, page, question, **kwargs):
            return answer.Answer("no_passage", [], [], None)

    net = Reader(NoWeights())
    assert net.choices.model is net.model
    raw = ["小明在看书。", "谁在看书？", "小明", "小安"]
    for i in (0, 1):
        p, _ = forms.print_page(raw, i)
        q, _ = sheets.form(*raw[:2], STYLES[i])
        assert layout(p) == independent_route(p) == "panel"
        assert layout(q) == independent_route(q) == "interval"
        assert net.read(q).status == "no_passage"
        from equisymbol.branches.runtime import failed

        net.choices.read = lambda *args, **kwargs: failed("lost_line")
        assert net.read(p).status == "lost_line"


def test_exact_position_rejects_different_copy_and_missing_columns():
    from research.united_reading.recount import columns, exact_targets
    from research.ink_span import sheets
    from research.ink_span.study import STYLES

    words = "阿宁先到北站，再到南站。"
    pixels, marks = sheets.form(words, "她先到哪里？", STYLES[1])
    ink, allowed = exact_targets(pixels, marks, {"北站"})
    boxes = [m.box for m in marks if m.role == 1]
    a = words.index("北站")
    b = words.index("南站")
    right = columns(ink, boxes[a : a + 2])
    assert right in allowed and right[1:] not in allowed
    assert columns(ink, boxes[b : b + 2]) not in allowed
