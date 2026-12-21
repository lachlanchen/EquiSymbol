import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol.visual_dialogue import ink_slots as layer
from research.ink_in_context import detector, press


def allcuts(parts):
    if not parts:
        yield ()
        return
    yield from allcuts(parts[1:])
    for j, (_, r) in enumerate(parts):
        for s in allcuts(parts[j + 1 :]):
            yield ((parts[0][0], r),) + s


def test_linear_partitions():
    rng = np.random.default_rng(56)
    for length in range(1, 15):
        for _ in range(7):
            active = rng.random(length) > 0.4
            scores = rng.normal(size=(3, length))

            def sum_score(s):
                return sum(
                    scores[1, left] + scores[2, r - 1] + scores[0, left:r].sum()
                    for left, r in s
                )

            best = max(allcuts(layer.runs(active)), key=sum_score)
            out = layer.segments(active, scores)
            assert tuple((left, r) for left, r, _ in out) == best
            assert sum(x[2] for x in out) == pytest.approx(sum_score(best))
    assert not layer.segments([1, 0, 1], np.zeros((3, 3)))
    with pytest.raises(ValueError):
        layer.segments([1, 0], np.zeros((3, 3)))


def scene(swapped):
    z = np.zeros((45, 275), np.uint8)
    z[8:32, 15:25] = 127
    z[8:32, 210:225] = 75
    z[8:32, 104:111] = 210
    box = []
    for i, j in enumerate([1, 0] if swapped else [0, 1]):
        x = 50 + i * 90
        if j:
            z[9:15, x + 3 : x + 16 : 2] = 162
        else:
            z[11:23, x + 2 : x + 7] = 240
        b = layer.tight(z, x, 5, x + 18, 30)
        box.append(layer.Slot(b, (8, 32), 1.0))
    return Image.fromarray(255 - z), tuple(box)


def test_blank_stability_and_bytes():
    a, ab = scene(False)
    b, bb = scene(True)
    x, c = layer.frame(a, ab)
    y, d = layer.frame(b, bb)
    assert x.tobytes() == y.tobytes() and c == d
    r = layer.glyphs(a, ab)
    assert len(r.cells) == 2 and r.cells == layer.glyphs(b, bb).cells[::-1]
    assert (
        r.cells[0].text is None
        and r.cells[0].original().convert("L").tobytes() == a.crop(ab[0].box).tobytes()
    )
    assert len(layer.glyphs(a, ())) == 0


def test_cuts_and_training():
    view, boxes = scene(False)
    a = layer.grey(view)
    assert len(list(layer.lines(a))) == 1
    loc = [dict(rect=s.box, key=press.signature(press.chip(a, s.box))) for s in boxes]
    samples = list(
        detector.windows(a, loc, np.random.default_rng(123), detector.Counter())
    )
    assert len(samples) == 4
    x, y = (torch.from_numpy(np.stack(col)) for col in zip(*samples))
    model = layer.LineNet()
    logits = model(x)
    assert logits.shape == y.shape
    detector.loss(logits, y.float()).backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    assert layer.locate(model.eval(), Image.new("L", (130, 50), 255)) == ()
    with pytest.raises(ValueError):
        layer.frame(view, [layer.Slot((-1, 0, 2, 2), (0, 5), 1.0)])


def test_one_gap_two_different_spans():
    a, x = scene(False)
    b, y = scene(True)
    a.paste(255, (103, 0, 112, 40))
    b.paste(255, (103, 0, 112, 40))
    one, i = layer.frame(a, x)
    two, j = layer.frame(b, y)
    assert one.tobytes() == two.tobytes() and i == j and i[0][0] < i[1][0]
