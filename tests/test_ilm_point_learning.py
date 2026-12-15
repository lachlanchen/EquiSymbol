from copy import deepcopy
import torch
from radial.ilm.ink import SIZE, MAX_KEY
from radial.ilm.point import Field, Request, loss
from radial.ilm.point_learning import (
    Apprentice,
    Lesson,
    Link,
    concealed,
    freeze,
    means,
    optimizer,
    rate,
    update,
)


def sample():
    torch.manual_seed(153)

    def side(n):
        return Field(
            torch.randint(256, (1, n, SIZE), dtype=torch.uint8), torch.zeros((1, n), dtype=torch.long)
        )

    a, b = side(20), side(19)
    groups = Link(
        torch.tensor([[-1, 0, 0] + list(range(1, 18))]),
        torch.tensor([[0, 1, 1] + list(range(2, 18))]),
        torch.ones((18, 2), dtype=torch.long),
    )
    groups.counts[0, 0] = 2
    groups.counts[1, 1] = 2
    q = Request(torch.randint(256, (1, 2, MAX_KEY, SIZE), dtype=torch.uint8), torch.tensor([[5, 9]]))
    return Lesson(a, b, groups, q, torch.tensor([[[1, 99], [-2, -2]]]))


def test_cut_invariant():
    sample0 = sample()
    p = sample0.labels
    chosen = torch.tensor([True, True] + [False] * 16)
    assert torch.equal(
        concealed(p.first, chosen), torch.tensor([[False, True, True, True] + [False] * 16])
    )
    vectors = torch.arange(20.0)[None, :, None]
    centres = means(vectors, p.first, p.counts[:, 0])
    assert centres[:3].flatten().tolist() == [1.5, 3.0, 4.0]
    for n in range(32):
        assert len(freeze(n, "cpu")) == n
        if n:
            assert freeze(n, "cpu").any()
    assert abs(rate(100, 100) - 0.00006) < 1.0e-8


def test_blindness_and_gradient():
    lesson = sample()
    a = Apprentice("predict")
    labels = lesson.labels
    chosen = torch.tensor([True, True] + [False] * 16)
    before, m0, count = a.objective(lesson, chosen)
    assert count == 3 and m0 == 2
    change = deepcopy(lesson)
    change.first.page[concealed(labels.first, chosen)] = 255
    change.answers.fill_(-1)
    assert torch.equal(before, a.objective(change, chosen)[0])
    before.backward()
    assert any(t.grad is not None and t.grad.abs().sum() > 0 for t in a.model.parameters())
    b = Apprentice("fixed")
    b.load_state_dict(a.state_dict())
    objective, bits = b(lesson, chosen)
    assert bits[3] == 3 and torch.isfinite(bits).all()
    objective.backward()
    reference = deepcopy(a.model)
    reference.zero_grad()
    loss(reference(lesson.first, lesson.request).logits, lesson.answers).backward()
    for t, s in zip(b.model.parameters(), reference.parameters(), strict=True):
        assert torch.equal(t.grad, s.grad)
    assert all(t.grad is None for t in b.teacher.parameters())


def test_one_step_and_no_pairs():
    episode = sample()
    for branch in ("fixed", "learned", "predict"):
        net = Apprentice(branch)
        opt = optimizer(net)
        first = next(net.teacher.parameters()).clone()
        log = update(net, opt, episode, 1, 10)
        assert log.numel() == 12 and torch.isfinite(log).all()
        torch.testing.assert_close(
            next(net.teacher.parameters()), first.lerp(next(net.model.parameters()), 0.004)
        )
        labels = episode.labels
        none = episode._replace(
            labels=Link(
                torch.full_like(labels.first, -1), torch.full_like(labels.second, -1), labels.counts[:0]
            )
        )
        one = update(net, opt, none, 2, 10)
        assert torch.isfinite(one).all() and one[1:4].sum() == 0
