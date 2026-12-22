import numpy as np
import pytest
import torch
from equisymbol.visual_dialogue import paired_letters as m, phrase_writer as p


def fixture():
    torch.manual_seed(3)
    rng = np.random.default_rng(18)

    def book():
        a = rng.integers(0, 256, (13, 8, 8), dtype=np.uint8)
        a[0] = 0
        return p.Book(
            a, [[1, 2, 3, 4], [2, 3, 5, 4], [12, 5, 3, 1], [5, 6, 4, 7]], 12, "cpu"
        )

    shape = p.Shape(width=24, heads=2, blocks=1, classes=12, hidden=40, side=8)
    net = p.Writer(4, shape)
    return net, (book(), book()), torch.randint(0, 13, (8, 64))


def test_compiled_geometry_matches_both_logits_and_full_law():
    net, books, x = fixture()
    paired = m.prepare(net, books)
    assert paired[0].phrases.data_ptr() == paired[1].phrases.data_ptr()
    assert not paired[0].cells.equal(paired[1].cells)
    eyes = [net.eye(b) for b in books]
    for i in range(2):
        a = net(x, books[i], eyes[i])
        b = net(x, books[i], p.Eye(eyes[i].cells, eyes[1 - i].phrases))
        r = m.dynamic(net, x, books[i], books[1 - i])
        cached = net(x, books[i], paired[i])
        assert all(x.equal(y) for x, y in zip(r, cached))
        assert (
            a.letters.equal(r.letters)
            and a.table.equal(r.table)
            and a.gate.equal(r.gate)
        )
        assert torch.allclose(r.binding, (a.binding + b.binding) / 2, atol=5e-6)
        qa, qb, qr = [y.binding.double().log_softmax(-1) for y in (a, b, r)]
        expected = (qa + qb) * 0.5
        saving = qr - expected
        bound = -torch.logsumexp(expected, 1, keepdim=True)
        assert (bound > 0).all()
        assert torch.allclose(saving, bound, atol=5e-6)
        other = qr.softmax(-1).roll(1, 1).log()
        assert ((other - expected) < bound).any(1).all()


def test_gradient_to_both_drawings():
    net, books, x = fixture()
    a, b = (net.eye(k) for k in books)
    for v in [a.phrases, b.phrases]:
        v.retain_grad()
    out = net(x, books[0], m.combine(a, b)[0])
    targets = torch.arange(len(x)) % 4
    p.observe(out, books[0], targets).sum().backward()
    assert a.phrases.grad.equal(b.phrases.grad)
    assert a.phrases.grad.norm() > 0
    assert all(q.grad is not None and q.grad.isfinite().all() for q in net.parameters())


def test_reject_alias_and_missing_rows():
    net, books, x = fixture()
    a, b = books
    first = b.library[:1].repeat(4, 1).numpy()
    aliases = p.Book(b.pixels.numpy(), first, b.classes, "cpu")
    with pytest.raises(ValueError):
        m.check((a, aliases))
    with pytest.raises(ValueError):
        m.check((b,))
    v = net.eye(a)
    with pytest.raises(ValueError):
        m.combine(v, p.Eye(v.cells, v.phrases[:-1]))


def test_reprojection_reverses_answer():
    a = torch.tensor([[0.6, 0.8], [0.8, 0.6]])
    b = torch.tensor([[0.6, -0.8], [0.8, 0.6]])

    def eye(k):
        return p.Eye(k, k)

    mean = m.combine(eye(a), eye(b))[0].phrases
    z = torch.tensor([1.0, 0.0])
    assert (mean @ z).argmax() == 1
    assert (torch.nn.functional.normalize(mean) @ z).argmax() == 0


def test_average_can_choose_neither_individual_mode():
    # A third choice can win after averaging.
    a = torch.tensor([4.0, 3.0, 0.0])
    b = torch.tensor([0.0, 3.0, 4.0])
    r = (a + b) / 2
    assert r.argmax() == 1 and r.argmax() != a.argmax() and r.argmax() != b.argmax()
