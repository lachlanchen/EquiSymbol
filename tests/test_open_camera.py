"""Low-cost checks of the actual compositor and optical schedule."""

from collections import Counter
from itertools import islice
from types import SimpleNamespace

import numpy as np

from research.open_reading import lines, camera


def test_render_from_training_only(monkeypatch):
    def sample(lang):
        return [
            "Only a named line of text."
            if lang == "en"
            else "一个真正的例子可以检查训练是否保留字形。"
        ]

    monkeypatch.setattr(lines.d, "strings", sample)
    monkeypatch.setattr(lines, "N", 8)
    k = SimpleNamespace(keys=[None] * 96 + ["水", "火"])
    rng = np.random.default_rng(707)
    seen = set()
    for cases in (
        lines.english(rng, Counter(), lines.en.faces()),
        lines.chinese(rng, Counter(), k),
    ):
        for text, x, m in islice(cases, 8):
            assert text and m["source"] is not None and x.any()
            assert x.shape == (32, 768)
            seen.add(x.tobytes())
    assert len(seen) > 10


def test_fresh_schedule_inherits_only_step():
    assert camera.Fresh.step is camera.prior.Fit.step
    assert not issubclass(camera.Fresh, camera.prior.Fit)
    steps, sig = camera.prior.order()
    assert steps.shape == (24576, 96)
    assert len(sig) == 64
    assert steps.size == 2 * 12 * lines.N
