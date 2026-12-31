from types import SimpleNamespace

import numpy as np
import torch

from research.return_value import printed_targets as run


def test_window_and_expression_targets_are_both_accessible(monkeypatch):
    def build(self, _):
        self.device = "cpu"
        self.labels = np.array([[8, 2], [4, 1]], dtype=np.uint16)
        self.target = torch.tensor(self.labels.astype("i8"))
        self.expressions = torch.tensor([[3, 7, 9, 9], [3, 8, 0, 0]])

    base = run.learning.Printed
    monkeypatch.setattr(base, "__init__", build)
    visited = []

    def inspect(name):
        course = run.learning.Printed("test")
        assert course.window_targets.tolist() == course.target.tolist()
        assert course.labels(SimpleNamespace(documents=[1, 0])).tolist() == [
            [3, 8, 0, 0],
            [3, 7, 9, 9],
        ]
        visited.append(name)

    monkeypatch.setattr(run.train, "main", inspect)
    run.main("probe")
    assert visited == ["probe"] and run.learning.Printed is base
