import os
import numpy as np
import torch
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication
from research.train_stream_contrast import render, key, objective


def test_visible_inline_drawing_is_the_actual_rectangle():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    f = QFont("Liberation Serif")
    f.setPixelSize(20)
    art = np.full((24, 16), 255, dtype="u1")
    art[2:19, 5:12] = 34
    a = render(
        164, 42, [(46, 26, "old", True), (69, 26, "type", False)], f, art, (49, 2), (16, 24), True
    )
    assert app and a.min() == 0
    assert np.array_equal(art, a[2:26, 49:65])
    assert key(art) != key(art.reshape(16, 24))


def test_hard_rows_have_greater_effect_and_sign():
    x = torch.zeros(48)
    x[:12] = 0.01
    x.requires_grad_(True)
    objective(x).backward()
    d = x.grad
    assert torch.all(d[:12] > d[12:24] * 2)
    assert d[:36].min() > 0 and d[36:].max() < 0
    assert torch.isfinite(objective(torch.linspace(-10000, 10000, 48)))
