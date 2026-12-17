"""Physical boundary tests exercise biases, residuals and horizontal neighbors."""

from types import SimpleNamespace
import torch
import numpy as np
import pytest

from equisymbol.line_packing import pack, length, check_filters, propagate, prepared, LINES
from equisymbol.visual_moments import Bands
from equisymbol.visual_features import Camera
from equisymbol.phrase_reader import Reader
from research.visual_phrases.test_reader import fixture


def trial(bands, grid):
    count, height, width = grid.shape
    n, _ = length(grid)
    plane = np.full((height, n + 16), 231, np.uint8)
    indices = np.full(LINES, -1, np.int64)
    stride = pack(grid, plane, indices)
    assert stride == width // 2 + 1
    assert (indices[:count] == stride * np.arange(1, count + 1) - 1).all()
    assert not plane[:, n:].any()
    assert np.array_equal(plane[:, :n].reshape(32, count, -1)[:, :, :width], grid.transpose(1, 0, 2))
    with torch.no_grad():
        results = propagate(bands, torch.from_numpy(plane), torch.from_numpy(indices))
    return [x[: stride * count].reshape(count, stride, -1)[:, :-1] for x in results]


@pytest.mark.parametrize("count,width", [(1, 38), (3, 64), (8, 102), (64, 36)])
def test_isolation(count, width):
    torch.manual_seed(423)
    net = Camera().eval()
    with torch.no_grad():
        for layer in net.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.bias.uniform_(-0.65, 0.65)
    operator = Bands(net, "cpu")
    check_filters(operator.body, operator.locate)
    grid = np.random.default_rng(613).integers(0, 256, (count, 32, width), dtype="u1")
    # Deliberately leave visible marks on the boundaries.
    grid[:, :, 0] = 255
    grid[:, :, width - 1] = 149
    result = trial(operator, grid)
    for a, b in zip(result, operator(grid), strict=True):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=2e-5)
    grid[0] = 0
    other = trial(operator, grid)
    for a, b in zip(result, other, strict=True):
        assert torch.equal(a[1:], b[1:]) and not torch.equal(a[0], b[0])


def test_invalid_overlap():
    for shape in [(2, 32, 7), (65, 32, 32), (1, 31, 64), (63, 32, 524), (0, 32, 46)]:
        with pytest.raises(ValueError):
            length(np.zeros(shape, np.uint8))
    for rows in range(1, 65):
        grid = np.zeros((rows, 32, 2 * (16384 // rows)), np.uint8)
        n, k = length(grid)
        assert n <= k and k % 2 == 0
        with pytest.raises(ValueError):
            pack(grid, np.empty((32, n - 2), np.uint8), np.zeros(LINES, np.int64))


def test_unknown_receptive_field():
    operator = Bands(Camera().eval(), "cpu")
    operator.body[2][0].dilation = (1, 2)
    with pytest.raises(ValueError):
        check_filters(operator.body, operator.locate)


def test_move_linear_conversions_only():
    torch.manual_seed(8652)
    net = Reader(512).eval().requires_grad_(False)
    source = SimpleNamespace(net=net)
    other = prepared(source)
    assert net.layers[0].up.weight.dtype == torch.float32
    assert other.net.layers[0].up.weight.dtype == torch.bfloat16
    assert other.net.layers[0].norm.weight is net.layers[0].norm.weight
    assert other.net.book.codes is net.book.codes
    data = fixture()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        a, b = net(data), other.net(data)
    assert torch.equal(a, b)


def test_two_formats_and_stability():
    from . import program

    rows = []
    for kind in ("clean", "jpeg"):
        for i in range(32):
            sample = dict(same=True, confidence=0.0, drift=0.0)
            rows.append(
                dict(
                    format=kind,
                    ordinal=i,
                    stable={k: True for k in program.OPTIONS},
                    results={k: sample.copy() for k in program.OPTIONS},
                    times=[dict(ordinary=100, focus=90, packed=60) for _ in range(5)],
                )
            )
    assert program.summarize(rows)["selected"] == "packed"
    rows[-1]["stable"]["packed"] = False
    assert program.summarize(rows)["selected"] == "focus"
    rows[0]["results"]["focus"]["same"] = False
    assert program.summarize(rows)["selected"] == "ordinary"
    rows[0]["results"]["focus"]["same"] = True
    rows[-1]["times"] = [dict(ordinary=100, focus=500, packed=60) for _ in range(5)]
    assert program.summarize(rows)["selected"] == "ordinary"


def test_complete_development_required():
    from . import execution as e

    items = [
        dict(
            camera="bound",
            same=True,
            scan=True,
            fields=True,
            pictures=dict(visual=True, evidence=True),
            stable=3 if i < 256 else 0,
            repeats=3 if i < 256 else 0,
            confidence=0.0,
            probability=1e-7,
            format=e.r.VIEWS[i % 2],
            condition=e.emit.base.large.ASK[(i // 2) % 2],
        )
        for i in range(3080)
    ]
    assert e.eligibility(items)
    items[1]["stable"] = 2
    assert not e.eligibility(items)
    items[1]["stable"] = 3
    items[600]["same"] = False
    assert not e.eligibility(items)
