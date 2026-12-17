"""No real answers, calibration records or fitted tensors needed here."""

import torch
import pytest
from types import SimpleNamespace

from . import course as c, fit


class Field(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.score = torch.nn.Parameter(torch.zeros(2, 3, 96))

    def forward(self, page, bank):
        return self.score.masked_fill(bank, -torch.inf).flatten(1)


def test_frozen_counts_and_orders(tmp_path):
    d = tmp_path / "train"
    q = dict(question="?", passage="AB", language="en")
    sources = [dict(q, sites=[[0, 2]], absent=False), dict(q, language="zh", sites=[], absent=True)]
    c.project.encode(d, sources, {ord(t): i for i, t in enumerate("?AB", 1)})
    run = c.Course("train", "cpu", tmp_path)
    assert run.length == 1 and len(run.plans) == 2 and len(run.rows) == 9
    for i in range(2):
        page, labels, k = run[i]
        assert not k and labels.shape == (9, 1) and int((labels < 0).sum()) == 8
        assert page.source[:, :3].tolist() == [[1, 2, 3]] * 9 and page.source[:, 3:].sum() == 0
        assert page.layout.shape == (9, 64, 18)
    assert run.signature() == c.Course("train", "cpu", tmp_path).signature()
    with pytest.raises(ValueError):
        c.Course("dev", "cpu", tmp_path)
    with pytest.raises(ValueError):
        fit.paths("original")


def test_backprop_into_existing_energies():
    s = torch.tensor([[1, 2], [1, 2]])
    page = SimpleNamespace(sizes=s)
    empty = torch.ones((2, 3, 96), dtype=torch.bool)
    empty[:, 1, :2] = False
    empty[:, 2, 0] = False
    for arm in c.ARMS:
        f = Field()
        opt = torch.optim.SGD(f.parameters(), lr=0.01)
        examples = (page, torch.tensor([[-1, -1], [0, 1]]), 0)
        out = c.update(f, opt, empty, examples, 1, 20, arm)
        result = c.progress(out, 1)
        assert result["queries"] == 2 and result["absent"] == 1
        assert result["right_without_threshold"] == 1
        assert f.score.grad.isfinite().all() and (f.score[1, 1, :2] > 0).all()
        if arm == "positive":
            assert not f.score[0].any() and result["absent_sum"] == 0
        else:
            assert (f.score[0][~empty[0]] < 0).all()
            assert result["absent_sum"] == pytest.approx(0.69314718)
