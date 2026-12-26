"""Physical line boundaries, normal equations, real hooks and paired obstructions."""

from hashlib import sha256
from itertools import product
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save

from equisymbol.visual_dialogue import reading_gain as g, reading_rotation as r
from equisymbol.visual_dialogue import print_run, writing_span as w, ink
from radial.stream_folio import Folio, Glyph
from research.writing_span import fit, grade, recount, write, replay, seal
from research.ink_prediction import study as prior
from test_reading_rotation import Site


def test_rendering():
    lab = Glyph.from_image(Image.new("RGB", (32, 32), "black"))
    for n in (1, 2, 34, 35, 36, 64):
        for q in (n - 1, 0, None):
            cells = Folio(tuple(ink.LINE if i == q else lab for i in range(n)))
            proof, boxes = print_run.proof(cells)
            assert fit.fits(cells) == (len({b[1] for b in boxes}) == 1)
            assert proof.height >= 32
    assert fit.fits(Folio((lab,) * 35))
    assert not fit.fits(Folio((lab,) * 36))


def test_prevalence_keeps_all_ties_and_smaller_integer():
    assert (
        fit.cutoff(np.array([1, 1, 1, 1, 0], bool), np.array([1, 2, 2, 9, 3]), 2) == 1
    )
    assert (
        fit.cutoff(np.array([1, 1, 1, 1, 0], bool), np.array([1, 2, 2, 9, 3]), 3) == 2
    )


@pytest.mark.parametrize("constant", [False, True])
def test_ridge(constant):
    x = np.random.default_rng(791).normal(size=(50, 19))
    x[:, -1] = x[:, 2]  # duplicate feature
    y = ((x[:, :2] > 0) & (~np.bool_(constant))).astype(float)
    c, b, q = fit.ridge(x, y)
    design = np.column_stack(
        [x / np.linalg.norm(x, axis=1, keepdims=True), np.ones(len(x))]
    )
    # Independent augmented least-squares method
    augmented = np.vstack([design, np.eye(20)[:-1]])
    sol = np.linalg.lstsq(augmented, np.vstack([y, np.zeros((19, 2))]), rcond=None)[0]
    np.testing.assert_allclose(c.numpy(), sol.T, atol=1e-6, rtol=0)
    np.testing.assert_allclose(
        w.scores(torch.from_numpy(x), c).numpy(), q, atol=1e-12, rtol=0
    )
    assert all(v["rounded_gap_bound_estimate"] < 1e-10 for v in b.values())


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = Site()
        self.post_attention_layernorm = Site()

    def forward(self, x):
        return self.post_attention_layernorm(self.input_layernorm(x))


def setup_reader():
    torch.manual_seed(744)
    plane = r.Rotation("plane").eval().requires_grad_(False)
    plane.vectors[:, 1].normal_(0, 0.008)
    blocks = torch.nn.Sequential(*[Layer() for _ in range(g.BLOCKS)]).eval()
    net = NS(language_model=NS(layers=[None] * g.START + list(blocks)), training=False)
    coeff = torch.zeros(w.PARAMETERS)
    coeff[-1] = 0.5
    coeff[0] = 1.0
    x = torch.randn(3, 6, g.WIDTH, dtype=torch.bfloat16)
    x[:, -1, 0] = torch.tensor([-1, 1, 0], dtype=x.dtype)
    return plane, blocks, net, coeff, x


@torch.inference_mode()
def test_mixed():
    p, blocks, net, q, x = setup_reader()
    update = w.Line(p, q, control=-q)
    tail = x[:, :1].clone()
    tail[:, :, 0] *= -1
    with p.apply_to(net):
        turned = [blocks(h) for h in (x, tail)]
    assert not torch.equal(turned[0], x)
    before = replay.hooks(blocks)
    with update.apply_to(net) as event:
        for z, ref in zip((x, tail), turned, strict=True):
            y = blocks(z)
            assert torch.equal(y[1], ref[1])
            assert torch.equal(y[[0, 2]], z[[0, 2]])
    assert event.calls == 2 and [r["plane"] for r in event.report()] == [
        False,
        True,
        False,
    ]
    assert replay.hooks(blocks) == before and torch.equal(blocks(x), x)
    assert not p.in_use and not update.busy


@torch.inference_mode()
def test_interruption():
    p, blocks, net, q, x = setup_reader()
    update = w.Line(p, q)
    before = replay.hooks(blocks)
    with pytest.raises(ValueError, match="reorder"):
        with update.apply_to(net):
            blocks(x)
            blocks(x[:1])
    assert update.latest is None and not p.in_use and not update.busy
    assert before == replay.hooks(blocks)
    with pytest.raises(RuntimeError):
        with update.apply_to(net), update.apply_to(net):
            pass
    assert before == replay.hooks(blocks)


def test_file(tmp_path):
    p = tmp_path / "v"
    v = torch.randn(w.PARAMETERS)
    b = save({"line": v})
    p.write_bytes(b)
    pin = sha256(b).hexdigest()
    assert torch.equal(w.read("line", pin, file=p), v)
    with pytest.raises(ValueError):
        w.read("token", pin, file=p)
    with pytest.raises(ValueError):
        w.read("line", "unauthenticated", file=p)


def test_all_oppositions():
    groups = []
    trace = {}
    for i, (a, b, x, y) in enumerate(
        product(
            product([0, 1], repeat=2),
            product([0, 1], repeat=2),
            [0, 0.5, 1],
            [0, 0.5, 1],
        )
    ):
        for pair, q in ((a, x), (b, y)):
            item = (pair[0], 0, pair[1], pair[int(q > 0.5)])
            scores = {
                name: {"photograph": {"exact": correct}}
                for name, correct in zip(prior.ARMS, item, strict=True)
            }
            trace[len(groups), "photograph"] = {"gate": {"line": q}}
            groups.append(dict(task="reading", family=i, scores=scores))
    first = grade.conflicts(groups, trace)
    assert first == recount.classes(groups, trace)
    a = first["reading"]
    assert a["reachable"] == 81 and a["opposed"] == 18 and a["order_conflict"] == 12
    assert a["solved"] == 36 and a["opposed_solved"] == 4
    assert write.root("line", "breadth", 0).name == "00000" and callable(seal.main)
