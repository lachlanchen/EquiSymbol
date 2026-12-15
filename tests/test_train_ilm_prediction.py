"""Compare the actual updates, including the no-feedback condition and a checked restart."""

from copy import deepcopy
import torch
from radial.stream_glance import Selector
from radial.stream_image_pointer import Page
from research import train_ilm_prediction as fit


def batch():
    torch.set_num_threads(1)
    torch.manual_seed(525)
    page = Page(
        torch.randint(1, 93, (4, 32)),
        torch.randint(0, 256, (4, 32, 18), dtype=torch.uint8),
        None,
        torch.tensor([[3, 22], [3, 22], [6, 20], [6, 20]]),
    )
    bank = torch.rand(94, 256)
    labels = torch.tensor([[8 * 96 + 1, -1]] * 2 + [[9 * 96, 13 * 96]] * 2)
    return page, bank, labels, True


def test_same_without_feedback():
    prepared = batch()
    p, b, gold, paired = prepared
    parent = Selector("shift").eval().requires_grad_(False)
    old = deepcopy(parent)
    opt = fit.earlier.setup(old, "cpu")

    def step(i):
        return fit.earlier.lesson.update(
            old,
            opt,
            "find",
            i,
            100,
            lambda _: fit.earlier.objective(old(p, b), gold, paired, True),
            cuda=False,
        )

    metrics = [step(i) for i in (1, 2, 3)]
    assert fit.tools.signature(old) != fit.tools.signature(parent)
    student, opt = fit.prepare(deepcopy(parent), "cpu", 604107)
    assert student.reader.training and not student.target.training
    assert all(x.requires_grad for x in student.reader.parameters())
    assert not any(x.requires_grad for x in student.target.parameters())
    for i, m in enumerate(metrics, 1):
        current = fit.update(student, opt, prepared, "detached", 604107, i, 100)
        torch.testing.assert_close(current[: len(m)], m, rtol=0, atol=0)
    assert fit.tools.signature(old) == fit.tools.signature(student.reader)
    pred, opt = fit.prepare(deepcopy(parent), "cpu", 604107)
    steps = [fit.update(pred, opt, prepared, "effect", 604107, i, 100) for i in (1, 2, 3)]
    assert fit.tools.signature(pred.reader) != fit.tools.signature(student.reader)
    assert steps[0][9] > 0 and fit.describe(sum(steps), 3)["questions"] == 12


def test_resume_and_metrics(tmp_path):
    data = batch()
    base = Selector("shift")
    for mode in fit.task.MODES:
        learner, opt = fit.prepare(deepcopy(base), "cpu", 604108)
        fit.update(learner, opt, data, mode, 604108, 1, 100)
        root = tmp_path / mode
        root.mkdir()
        tags = dict(mode=mode)
        fit.tools.save(root, learner, opt, dict(job=tags, step=1))
        a = fit.update(learner, opt, data, mode, 604108, 2, 100)
        other, opt = fit.prepare(Selector("shift"), "cpu", 604108)
        assert fit.tools.resume(root, other, opt, tags)["step"] == 1
        b = fit.update(other, opt, data, mode, 604108, 2, 100)
        assert torch.equal(a, b)
        assert fit.tools.signature(other) == fit.tools.signature(learner)
        assert sum(t.numel() for t in learner.head.parameters()) == 16704
    assert fit.moments(torch.ones((7, 5)))["effective_rank"] == 0
    assert abs(fit.moments(torch.eye(6))["effective_rank"] - 5) < 1e-9
