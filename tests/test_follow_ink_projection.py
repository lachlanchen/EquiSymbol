import pytest
import torch
from research.follow_ink import project as p


def test_schedule_keeps_complete_pairs_and_short_shard():
    n = 16 * 11
    rows = [
        dict(id=str(x // 2), student=dict(ids=range(212 + x % 490)), y=[100] * 24)
        for x in range(n)
    ]
    plan = p.schedule(rows)
    s = p.width_summary(rows, plan)
    assert (
        s["steps"] == 11
        and s["epochs"][0] == [0, 8]
        and sorted(s["epochs"][1]) == [0, 8]
    )
    assert (
        s["decisions"] == 24 * n
        and s["max_positions"] <= 4096
        and s["max_labels"] <= 384
    )
    for g in (g for batch in plan for g in batch):
        assert all(a + 1 == b and a % 2 == 0 for a, b in zip(g[::2], g[1::2]))
    rows[0]["id"] = "wrong"
    with pytest.raises(ValueError):
        p.schedule(rows)


def test_lossless_vision_scale():
    x = torch.arange(256, dtype=torch.uint8)
    image = p.unroll(x)
    assert (float(image[0]), float(image[-1])) == (-1.0, 1.0)
    assert torch.equal(x, image.add(1).mul_(127.5).round_().byte())
