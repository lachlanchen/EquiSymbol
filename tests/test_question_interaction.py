import torch
import math
from research.reading_transfer.interaction import losses


def test_pair_mass_with_different_question_widths():
    x = torch.full((3, 6 * 96), -torch.inf, dtype=torch.float64)
    sizes = torch.tensor([[1, 4], [2, 4], [2, 4]])
    addresses = torch.tensor([[0, 96], [192, -1], [0, -1]])
    for i, p in enumerate([[2, 3, 4, 1], [3, 1, 5, 1], [6, 1, 2, 1]]):
        x[i, torch.arange(4) * 96 + sizes[i, 0] * 96] = torch.tensor(p, dtype=x.dtype).log()
    x.requires_grad_()
    a, b, d = losses(x, sizes, addresses, 1)
    assert torch.allclose(a, torch.tensor([2, 2, 10 / 6], dtype=x.dtype).log())
    assert math.isclose(d.item(), math.log(25 / 16))
    assert math.isclose(b.item(), math.log(1 + 16 / 25))
    assert torch.autograd.gradcheck(
        lambda t: losses(x + t, sizes, addresses, 1)[1],
        (torch.zeros(1, 6 * 96, dtype=x.dtype, requires_grad=True),),
        fast_mode=True,
    )


def test_exact_marginal_invariance_for_single_occurrence():
    x = torch.randn(4, 960, dtype=torch.float64)
    sizes = torch.tensor([[1, 8], [2, 8], [3, 7], [2, 8]])
    y = torch.tensor([[0], [96], [5], [0]])
    _, b, d = losses(x, sizes, y, 1)
    delta = torch.tensor([3.0, 8.0, 5.0, 2.0])[:, None].double().expand_as(x).clone()
    delta[0, 96:288] += 7
    delta[1, 192:384] += 7
    delta[0, 96] -= 4
    delta[1, 192] -= 4
    _, e, f = losses(x + delta, sizes, y, 1)
    assert torch.allclose(b, e) and torch.allclose(d, f)
    assert not losses(x, sizes, y, 0)[1].numel()


def test_unequal_lengths_and_paired_schedule(tmp_path, monkeypatch):
    import numpy as np
    from research.reading_transfer import corpus as c, batches as b

    monkeypatch.setattr(c, "ROOT", tmp_path)
    rows = []
    k = []
    s = []
    for j in range(133):
        q = 1 + j % 23
        n = 7 + 10 * (j // 2)
        rows.append((0, len(k), q, n, len(s), 1 + int(j % 2 == 0)))
        k.extend([60001] * q + [5 + j // 2] * n)
        s.extend([0] + ([96] if j % 2 == 0 else []))
    r = np.asarray(rows, c.FORMAT)
    p = np.arange(90, dtype="<u4").reshape(-1, 2)
    np.save(tmp_path / "pairs.npy", p, allow_pickle=False)
    r.tofile(tmp_path / "index")
    np.array(k, "<u2").tofile(tmp_path / "keys")
    np.array(s, "<u4").tofile(tmp_path / "sites")
    np.zeros((len(k), b.SIDE), "u1").tofile(tmp_path / "layout")
    course = b.Course(tmp_path / "layout", "cpu")
    assert b.digest(course.plans[0]) != b.digest(course.plans[1])
    for e in range(2):
        order = b.plan(r, p, e)
        assert order == course.plans[e]
        for i, u in enumerate(order):
            page, labels, n = course[e * len(order) + i]
            assert n == u.pairs
            assert page.source.shape == (len(u.rows), u.width)
            assert (page.source[:, 0] == 60001).all()
            for j, x in enumerate(u.rows):
                _, _, m, width, at, g = rows[x]
                assert (page.source[j, m : m + width] == 5 + x // 2).all()
                assert page.source[j, m + width :].count_nonzero() == 0
                assert labels[j, :g].tolist() == s[at : at + g]
                assert labels[j, g:].eq(-1).all()
                if j < n * 2:
                    assert u.rows[j] ^ 1 == u.rows[j ^ 1]
    assert b.rate(5, 100) == 1e-4 and math.isclose(b.rate(100, 100), 1e-5)


def test_real_shared_architecture_the_writer_stays_frozen():
    from equisymbol.context_reader import ContextReader
    from research.reading_transfer import learning as task
    from radial.stream_image_pointer import Page
    from radial.stream_attention_transfer import SIDE
    import copy

    torch.manual_seed(32)
    orig = ContextReader().requires_grad_(False).eval()
    bank = torch.randn((10, 384)).half()
    page = Page(
        torch.tensor([[3, 8, 7, 6, 5, 4, 3, 2], [1, 4, 8, 7, 6, 5, 4, 3]]),
        torch.zeros((2, 8, SIDE), dtype=torch.uint8),
        None,
        torch.tensor([[2, 5], [3, 5]]),
    )
    labels = torch.tensor([[1], [192]])
    heads = []
    before = task.backbone(orig)
    for mode in task.ARMS:
        model = copy.deepcopy(orig)
        opt = task.configure(model)
        trace = task.update(model, opt, bank, (page, labels, 1), 2, 10, mode)
        rec = task.report(trace, 1)
        assert rec["queries"] == 2 and rec["pairs"] == 1
        assert rec["assignment"] > 0 and rec["gradient"] > 0
        assert task.backbone(model) == before
        assert all(p.grad is None for k, p in model.named_parameters() if not task.adaptable(k))
        heads.append(model.ends[-1].weight.detach().clone())
    assert not torch.equal(*heads)
    assert all(not torch.equal(h, orig.ends[-1].weight) for h in heads)
