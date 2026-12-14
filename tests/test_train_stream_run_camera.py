import numpy as np
import torch
from research import train_stream_run_camera as fit
from research import prepare_stream_run_camera as prep
from research import assemble_stream_runs as source
from radial import stream_run_camera as m


def test_input_views_count_and_mask():
    bank = {}
    h = np.full((64, 64), 255, dtype=np.uint8)
    h[6:52, 17:35] = 0
    for name in prep.sign.ORDER:
        bank[name, 0] = [h]
    bank["print", 0] = [(h, -1.0)]
    bank["books", 0] = [(np.tile(h, (8, 8)), [[9, 9, 17, 17]])]
    bank["strips", 0] = [(np.tile(h, (2, 1)), True, [[17, 6, 35, 52], [17, 70, 35, 116]])]
    rng = np.random.default_rng(108)
    zeros = 0
    for i in range(128):
        kind, x, a, t, q = prep.example(bank, i, 0, rng)
        assert x.shape == (2, 48, 192)
        assert np.isfinite(a) and np.min(h) == 0
        if i % 16 < 4:
            assert len(q) == t == 0
            zeros += 1
        else:
            assert len(q) == m.decode(t)[0] - 1
            assert (np.diff([0, *q, 1]) > 0).all()
    assert zeros == 32
    for n in range(3, 514):
        sizes = list(source.lengths(n))
        assert min(sizes) >= 3 and max(sizes) <= 8 and sum(sizes) == n


def test_loss_equal_weighting_reject_and_mask():
    torch.manual_seed(7)
    grid = torch.randn(3, 2, 7, 48, requires_grad=True)
    classes = torch.tensor([0, 1, 14])
    logits = torch.randn(3, 15, requires_grad=True)
    goals = torch.zeros(3, 7)
    goals[1, 0] = 0.45
    goals[2] = torch.arange(1, 8) / 8
    total, classification, seams = fit.loss(logits, grid, classes, goals)
    expected = (
        sum(
            fit.loss(logits[i : i + 1], grid[i : i + 1], classes[i : i + 1], goals[i : i + 1])[2]
            for i in (1, 2)
        )
        / 2
    )
    torch.testing.assert_close(seams, expected)
    torch.testing.assert_close(total, classification + 1.6 * expected)
    total.backward()
    assert grid.grad[0].count_nonzero() == 0
    assert grid.grad[1, :, 1:].count_nonzero() == 0
    assert grid.grad[1, 1].count_nonzero() == 0
    assert grid.grad[2, 0].count_nonzero() == 0
    assert grid.grad[2, 1].abs().sum(1).min() > 0
    assert logits.grad.abs().sum(1).min() > 0
    assert fit.rate(8191, 8192) == 0.00004


def test_calibration_replayed_on_cpu():
    torch.manual_seed(15)
    sizes = range(15)
    previews = torch.randint(0, 256, (15, 2, 48, 192), dtype=torch.uint8)
    goals = torch.zeros(15, 7)
    for i in sizes:
        if i:
            n = m.decode(i)[0]
            goals[i, : n - 1] = torch.arange(1, n) / n
    row, val = fit.validate(m.Runs(), (previews, torch.zeros(15), torch.arange(15), goals))
    assert row["negatives"] == 1 and row["false_trigger"] == 0
    assert row["threshold"] >= 0.8 and val.shape == (15, 9)
