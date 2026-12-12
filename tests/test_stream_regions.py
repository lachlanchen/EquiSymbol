"""Analytic small regions and adversarial page edges."""

import numpy as np
from PIL import Image
import pytest
import torch
from safetensors.torch import save_file
from radial.stream_regions import Votes, Regions, consensus, conflict, extract
from research.train_stream_regions import objective
from research.stream_legend import sha


def test_duplicate_foreground_and_tiny_neighbour():
    ink = np.zeros((50, 70), bool)
    ink[3:33, 4:36] = True
    ink[2:36, 40:43] = True
    sites = np.array([(8, 8), (16, 16), (32, 32), (41, 8), (41, 30), (33, 11)])
    b = np.array([(4, 3, 36, 33)] * 3 + [(40, 2, 43, 36)] * 2 + [(25, 7, 36, 15)])
    marks = consensus(sites, b, np.array([0.99, 0.94, 0.97, 0.95, 0.97, 0.90]), ink)
    assert len(marks) == 2
    assert {m.box for m in marks} == {(4, 3, 36, 33), (40, 2, 43, 36)}
    assert conflict((0, 1, 15, 12), (4, 2, 7, 8))
    assert not conflict((0, 0, 7, 9), (7, 0, 8, 9))
    data = np.random.default_rng(3).integers(0, 255, (*ink.shape, 4), dtype="u1")
    p = Image.fromarray(data)
    cells = extract(p, marks).cells
    assert cells[1].rgba == data[2:36, 40:43].tobytes()
    assert cells[0].rgba == data[3:33, 4:36].tobytes()


@pytest.mark.parametrize("box", [(0, 0, 0, 0), (36, 1, 37, 20), (3, 3, 11, 36)])
def test_finite(box):
    torch.manual_seed(88)
    network = Votes()
    values = network(torch.rand(2, 1, 40, 40))
    score, s = objective(values, torch.tensor([box, box], dtype=torch.float32))
    score.backward()
    assert torch.isfinite(score) and torch.isfinite(s).all()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in network.parameters())
    if box[2]:
        assert network.predict.weight.grad[2:].abs().sum() > 0


def test_wrong_export(tmp_path):
    file = tmp_path / "votes.safetensors"
    save_file(Votes().state_dict(), file)
    reader = Regions.load(file, expected=sha(file), threshold=0.8)
    assert reader.propose(Image.new("RGB", (1297, 2), "white")) == ()
    with pytest.raises(ValueError):
        Regions.load(file, expected="bad", threshold=0.8)
    with pytest.raises(ValueError):
        reader.candidates(Image.new("RGB", (15, 15), "white"), floor=2)
