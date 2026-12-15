from copy import deepcopy
from math import log

import pytest
import torch
from radial.glyph_law import Shared, Dense
from research.glyph_law import search as s


def grid(n):
    palette = torch.zeros(n, 256, dtype=torch.uint8)
    palette[:, 0] = torch.arange(n) % 256
    palette[:, 1] = torch.arange(n) // 256
    return palette


@pytest.mark.parametrize("kind", [Shared, Dense])
@torch.inference_mode()
def test_mode_and_pixels(kind):
    torch.manual_seed(741)
    pen = kind(grid(544)).eval()
    wide = deepcopy(pen).double()
    x = torch.randn(9, 256)
    y = (torch.cat([pen(z[None, :]) for z in x]) * 255).round().byte()
    rows = [
        s.audit(pen, wide, h[None, :], v, [i % 2, i]) for i, (h, v) in enumerate(zip(x, y, strict=True))
    ]
    info = s.summary(rows)
    assert all(info[k] == 9 for k in ("same_id", "same_ink", "same_double", "same_ties"))
    assert info["normalization"] < 1e-12 and info["unsafe"] == 0
    assert info.get("flatten_error", 0) < 1e-12 and info.get("logit_difference", 0) < 1e-12
    assert s.summary([]) == dict(n=0)
    assert all(r["hits"] == len(x) for r in s.speed(pen, x, y, 2)["passes"])


@torch.inference_mode()
def test_ties_partial_and_omitted():
    m = Shared(grid(519))
    for par in m.parameters():
        par.zero_()
    x = torch.ones((1, 256))
    # The last root has seven members. Every output is equiprobable in exact arithmetic.
    scores, g, r, mac = s.active(m, x)
    assert (g, r, mac) == (2, 258 + 512, 258 * 256 + 256 * 112 + 512 * 112)
    # log(n) and -log_softmax(0)[0] need not use the same FP32 kernel.
    # For n=7 they differ by one ULP on the audit CPU.
    assert s.tied(scores) == s.tied(s.exhaustive(m, x))
    assert m.choose(x).item() == s.tied(scores)[0]
    assert float(scores.abs().max()) <= 4 * torch.finfo(torch.float32).eps
    v, stats = s.analytic(deepcopy(m).double(), x.double())
    assert (v.exp() - 1).abs().max() < 1e-14
    assert stats["flatten_error"] < 1e-14
    m.root.weight[12, 0] = log(256)
    assert s.active(m, x)[1] == 1
    m.root.weight[12, 0] += 1
    scores, g, r, mac = s.active(m, x)
    assert s.tied(scores) == [12] and g == 0 and mac == 258 * 256
    assert s.tied(s.exhaustive(m, x)) == [12]
