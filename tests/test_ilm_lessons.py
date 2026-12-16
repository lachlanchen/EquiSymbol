"""Real print atlas and camera. Small weights for gradient and ambiguity checks."""

from copy import deepcopy
import pytest
import torch

from equisymbol import lessons as s
from equisymbol import drawing
from equisymbol.horizon import Horizon


@pytest.fixture(scope="module")
def eye():
    return s.native.visual.camera(device="cpu")


def small(eye):
    torch.manual_seed(91547646)
    cfg = s.net.Configuration(
        page=s.net.Page(channels=12, heads=2, hidden=56, depth=1, groups=24),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=2,
        groups=64,
        distance=8,
    )
    _, buf = s._press()
    head = s.law.Shared(torch.frombuffer(bytearray(buf), dtype=torch.uint8).reshape(-1, 256))
    return s.native.Writer(eye, s.net.Writer(cfg, canvas=head).eval())


def ink(text):
    return s.print_answer(text).visual


def test_aliases():
    f, raw = s._press()
    assert len(f) == 37951 and len(set(f.values())) == 37729
    assert len(raw) == 37729 * 256
    assert len(ink("一二三ABC! 火水")) == 10
    same = [c for c in f if f[c] == f["水"]]
    assert len(same) >= 2 and s.print_answer(same[0]) == s.print_answer(same[1])
    with pytest.raises(ValueError, match="No drawing"):
        s.print_answer(chr(0x10FFFF))


def test_full_drawing_law(eye):
    w = small(eye)
    coach = s.VisualLoss(w)
    q = ink("水")
    answer = "A fire."
    replay = s.print_answer(answer)
    example = s.Lesson.make(None, q, answer)
    only = coach([example])
    assert not only.intervals and only.marks == 7 and only.actions == 8
    idx = [coach.index[s.native.read_bytes(g)] for g in replay.visual.cells]
    px, r = s.native.observe(w.camera, [example.page], "cpu")
    mem = w.model.encode(px.clone(), r.clone())
    p = drawing.score_memory(w.model, mem, [idx], verify=True)[0][0]
    from math import log

    assert only.nll.item() == pytest.approx(p.bits * log(2), rel=3e-6)


def test_no_names_or_fake_copies(eye):
    w = small(eye)
    coach = s.VisualLoss(w)
    q = ink("水")
    off = s.native.square(bytes(range(256)))
    new = s.Folio((off,))
    copy = s.quote_answer(new, 0, 1)
    with pytest.raises(ValueError, match="exact source"):
        coach([s.Lesson.make(None, q, copy)])
    custom = s.History(new, ("stamp",))
    with pytest.raises(ValueError, match="outside"):
        coach([s.Lesson.make(None, q, custom)])
    reply = s.concatenate(custom, "ok")
    conditioned = coach([s.Lesson.make(None, q, reply, start=1)])
    assert (conditioned.actions, conditioned.marks) == (3, 2)
    end = coach([s.Lesson.make(None, q, reply, start=3)])
    assert end.actions == 1 and end.marks == 0 and end.nll.isfinite()
    p = s.Folio((off, off, off))
    result = coach([s.Lesson.make(None, q, s.quote_answer(p, 0, 2), source=p)])
    assert result.actions == 2 and result.intervals == 1 and result.occurrences == 2


def test_exact_repeated_copy_mass(eye):
    w = small(eye)
    p = ink("ABABA")
    q = ink("AB")
    target = s.quote_answer(p, 0, 2)
    lesson = s.Lesson.make(None, q, target, source=p)
    loss = s.VisualLoss(w)([lesson])
    assert loss.occurrences == 3
    px, roles = s.native.observe(w.camera, [lesson.page], "cpu")
    memory = w.model.encode(px.clone(), roles.clone())
    h, _ = w.model.decode(memory, s.steps.fresh(1, torch.device("cpu")))
    starts = w.model.starts(memory, h)[0, 0].softmax(-1)
    probs = []
    for i in range(len(lesson.page.positions) - 1):
        if lesson.page.positions[i : i + 2] == q.cells:
            stop = w.model.stops(memory, h, torch.tensor([[i]]))[0, 0].softmax(-1)
            probs.append(starts[i] * stop[i + 1])
    torch.testing.assert_close(loss.copies, -torch.stack(probs).sum().log(), atol=2e-6, rtol=1e-5)
    loss.nll.backward()
    assert w.model.slots.weight.grad.norm().item() > 0
    assert w.model.end[0].weight.grad.norm().item() > 0


def test_mixed_jepa_batch(eye):
    w = small(eye)
    frozen = deepcopy(w.model).requires_grad_(False)
    predict = Horizon(24, horizon=2)
    q, p = ink("明"), ink("ABABA")
    mixed = s.concatenate("明", s.quote_answer(p, 1, 3), "月")
    lessons = [
        s.Lesson.make(None, q, "hello", start=1),
        s.Lesson.make(None, q, mixed, source=p),
        s.Lesson.make(None, q, ""),
    ]
    coach = s.VisualLoss(w)
    joint = coach(lessons, teacher=frozen, predictor=predict)
    assert joint.actions == 10 and joint.marks == 6 and joint.occurrences == 2 and joint.forecasts == 5
    sep = [coach([item], teacher=frozen, predictor=predict) for item in lessons]
    for k in ("verbs", "drawings", "copies", "direction"):
        torch.testing.assert_close(
            getattr(joint, k), sum(getattr(t, k) for t in sep), rtol=3e-6, atol=4e-6
        )
    (joint.nll + 0.5 * joint.direction).backward()
    assert all(p.grad is None for p in frozen.parameters())
    assert predict.predictor[-1].weight.grad.norm() > 0
    assert w.model.paint.members.weight.grad.norm() > 0
    assert w.model.page.training is False
