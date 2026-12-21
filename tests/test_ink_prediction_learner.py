from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import pytest
from research.ink_prediction import learner as l, bank, sources
from research.visual_dialogue import blocks
from equisymbol.visual_dialogue import prompt, ink_prediction as k
import numpy as np


def test_shift_and_duplicate_padding():
    x = torch.arange(2 * 8 * 2).reshape(2, 8, 2)
    y = [[51, 34, prompt.END], [40, prompt.END]]
    s, t, w = l.select(x, [3, 1], y)
    assert s.tolist() == [[4, 5], [6, 7], [8, 9], [16, 17], [18, 19]]
    assert t.tolist() == [51, 34, prompt.PAD + 1, 40, prompt.PAD + 1]
    assert w.tolist() == [1 / 3] * 3 + [0.5] * 2
    for a in ([7, 1], [3, 0]):
        with pytest.raises(ValueError):
            l.select(x, a, y)
    with pytest.raises(ValueError):
        l.select(x, [3, 1], [[3, prompt.PAD], y[1]])


def test_cache_roundtrip():
    rows = [
        dict(
            row=i,
            student=dict(ids=[5, 6]),
            teacher=dict(ids=[5]),
            y=[37 + i, prompt.END],
        )
        for i in range(2)
    ]
    seq = [[(0, 1)]]
    state = (
        torch.randn(2, 8, l.WIDTH, dtype=torch.bfloat16),
        torch.arange(64).view(4, 2, 8),
        torch.randn(4, l.WIDTH, dtype=torch.bfloat16),
        [2, 2],
        [r["y"] for r in rows],
    )
    store = {}
    bank.add(store, 0, 0, (0, 1), state)
    with TemporaryDirectory() as f:
        file = Path(f) / blocks.file(0)
        rec = blocks.export(file, store, 0, seq)
        with blocks.reader(file, rec, 0, seq) as fd:
            load = bank.load(fd, rows, 0, 0, (0, 1), "cpu")
            assert all(
                torch.equal(x, y) for x, y in zip(state[:3], load[:3], strict=True)
            )
            assert load[3:] == state[3:]
            rows[0]["y"][0] += 1
            with pytest.raises(ValueError):
                bank.load(fd, rows, 0, 0, (0, 1), "cpu")
        with file.open("ab") as out:
            out.write(b"x")
        with pytest.raises(ValueError):
            with blocks.reader(file, rec, 0, seq):
                pass


@pytest.mark.parametrize("predict", [True, False])
def test_projector_grad(predict, monkeypatch):
    # One projection contains a very large forbidden logit.
    monkeypatch.setattr(prompt, "PAD", 5)
    monkeypatch.setattr(prompt, "END", 7)
    monkeypatch.setattr(l, "LOGITS", 12)
    monkeypatch.setattr(l, "CHUNK", 4)
    head = torch.nn.Linear(16, 12, bias=False, dtype=torch.float64).requires_grad_(
        False
    )
    head.weight[6, 0] = 500
    x = torch.randn(9, 16, dtype=torch.float64).requires_grad_()
    teacher = torch.randn_like(x)
    labels = torch.arange(9) % 7
    w = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=torch.float64)
    levels = (
        k.Hierarchy.from_paths(
            np.array([4, 0, 4, 5, 0, 5, 0, 6, 0, 8, 0, 2, 3]),
            [0, 2, 5, 7, 9, 11, 12],
            2,
        )
        if predict
        else None
    )
    normal = k.conditional(l.logits(head, x), l.logits(head, teacher), labels, levels)
    cost = w.dot(normal) / 16
    cost.backward()
    dx, vals = l.backproject(head, x, teacher, labels, w, levels)
    torch.testing.assert_close(dx, x.grad, atol=1e-14, rtol=0)
    torch.testing.assert_close(
        (vals[0] + vals[2:6].mean()) / 16, cost, atol=1e-14, rtol=0
    )


def test_permitted_source_fields():
    assert set(sources.FIELDS) == {
        "question_id",
        "image_id",
        "image",
        "question",
        "set_name",
    }
