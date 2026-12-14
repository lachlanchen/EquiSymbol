"""No published answers or fitted states required."""

from collections import Counter
import numpy as np
import pytest
import torch

from radial.stream_glance import Selector
from radial.stream_image_pointer import Page
from research import enroll_stream_parallel as data
from research import prepare_stream_parallel as schedule
from research import train_stream_parallel as training


def test_literal_answers():
    refs = [dict(text="前前", answer_start=0), dict(text="後", answer_start=3)]
    assert data.addresses("前前前後", refs, True) == [1, 97]
    assert data.addresses("前前前後", refs, False) == [1, 97, 288]
    assert not data.addresses("前前前後", [dict(text="前前", answer_start=2)], True)
    assert data.addresses("前前前後", [dict(text="前前", answer_start=2)], False) == [1, 97]
    assert data.physical_ok([19, 14, 67, 92, 19, 14], [1, 385])
    assert not data.physical_ok([19, 14, 67, 92, 19, 14], [1])
    assert not data.addresses("x" * 100, [dict(text="x" * 97, answer_start=0)], True)


def test_screen():
    screen = data.Screen(data.normalize)
    screen.add("A Ｂ", "Ｑ ?", "一" * 64 + "末")
    assert screen.match("ab", ["anything"], "y") == "title"
    assert screen.match("new", ["q?"], "y") == "question"
    assert screen.match("new", ["x"], "first" + "一" * 64) == "window"
    assert screen.match("new", ["x"], "一" * 64 + "末") == "paragraph"
    assert screen.match("another", ["x"], "一" * 63) is None


def test_form_changes_are_bijective():
    table = data.turn()
    assert len(table) == 7358
    for a, b in table.items():
        assert a != ord(b) and table[ord(b)] == chr(a)
    assert "学读".translate(table) == "學讀"


def test_common_shape_and_complete_epochs():
    en = np.array([64, 65, 43, 50, 720, 960, 40])
    zh = np.array([203, 64, 703, 91, 800, 199, 630, 10, 70, 195, 710, 25, 450])
    ids = np.arange(len(en))
    base = np.arange(3)
    new = np.arange(3, len(zh))
    lessons, plan = schedule.schedule((en, zh), ids, base, new)
    assert plan["total"]["presentations"] == 4 * (7 + 2 * 13)
    assert plan == schedule.schedule((en, zh), ids, base, new)[1]
    assert plan["sha256"] != schedule.schedule((en, zh), ids, base, new, seed=1)[1]["sha256"]
    got = Counter()
    for key, size, a, b in lessons:
        source = en if key == "en" else zh
        assert size % 64 == 0 and min(len(a), len(b)) and len(a) == len(b)
        assert max(source[a].max(), source[b].max()) <= size <= 960
        if key == "new":
            assert max(a) < 3 and min(b) >= 3
        else:
            np.testing.assert_array_equal(a, b)
        got.update((key, int(i)) for i in b)
    assert len(got) == 20 and set(got.values()) == {4}
    assert training.interleave(np.array([5, 2])).tolist() == [10, 11, 4, 5]


def test_gradient_formula_and_one_sided_does_not_punish():
    assert training.check()["max_abs_error"] < 1e-14
    x = torch.tensor([[34.0, 6.0, -10.0, 2.0], [34.0, 6.0, -10.0, 2.0]], dtype=torch.double)
    assert abs(training.squared(x).item()) < 1e-14
    y = torch.tensor([[9.0, -torch.inf, 2.0, 0.0], [-8194.0, -torch.inf, 10.0, 1.0]], requires_grad=True)
    score = training.squared(y)
    assert 0 < score.item() < 1.0
    score.sum().backward()
    assert torch.isfinite(y.grad).all() and not y.grad[:, 1].any()
    with pytest.raises(ValueError):
        training.squared(x[:1])
    with pytest.raises(RuntimeError):
        training.squared(torch.tensor([[-torch.inf, 1.0], [1.0, 2.0]]))
    labels = torch.tensor([[0, 1], [0, 1]])
    assert (
        training.objective(x, labels, False, True)[0] == training.objective(x, labels, False, False)[0]
    )


def test_padded_gradient_and_optimizer():
    torch.set_num_threads(1)
    torch.manual_seed(41)
    net = Selector("shift").requires_grad_(False).eval()
    opt = training.setup(net, "cpu")
    bank = torch.randn(19, 256)
    sizes = torch.tensor([[4, 12], [4, 12], [5, 10], [5, 10]])
    x = torch.randint(1, 19, (4, 64), dtype=torch.int32)
    x[torch.arange(64)[None] >= sizes.sum(1, keepdim=True)] = 0
    p = Page(x, torch.zeros(4, 64, 18, dtype=torch.uint8), None, sizes)
    t = torch.tensor([[4 * 96, 6 * 96], [4 * 96, 6 * 96], [8 * 96, -1], [8 * 96, -1]])
    score = net(p, bank)
    score.retain_grad()
    loss, values = training.objective(score, t, True, True)
    loss.backward()
    assert score.grad.isfinite().all() and not score.grad[score == -torch.inf].any()
    assert all(a.grad is not None and a.grad.isfinite().all() for a in net.parameters())
    assert values[1] == 4 and values[5] == 2 and values[7] <= values[6]
    first = net.length.detach().clone()
    opt.step()
    assert not torch.equal(first, net.length)
    assert all(g["peak"] == 0.0003 for g in opt.param_groups)
    assert {g["weight_decay"] for g in opt.param_groups} == {0.0, 0.1}
