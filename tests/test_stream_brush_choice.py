import numpy as np
import torch
from research.select_stream_brush import group_tests, calibrate, from_state, take, precision


def test_selection_tolerance_both_sources():
    def metrics(hand, brush):
        return {
            k: dict(n=1000, correct=n, accuracy=n / 1000) for k, n in [("hand", hand), ("brush", brush)]
        }

    table = {
        "direct128": metrics(680, 790),
        "nested128": metrics(690, 791),
        "nested64": metrics(665, 775),
        "nested32": metrics(710, 774),
    }
    picked, rank, _ = take(table)
    assert picked == "nested64" and rank[0] == "nested32"
    assert from_state(picked) == ("nested", 64)
    assert from_state("direct128") == ("direct", 128)
    table["direct128"] = metrics(800, 895)
    assert take(table)[0] == "direct128"


def test_refusal_uses_groups_and_fraction():
    s = dict(
        id=torch.tensor([0, 0, 1, 0, 1]),
        group=torch.tensor([True, False, False, False, False]),
        confidence=torch.tensor([0.99, 0.2, 0.4, 0.602, 0.81]),
    )
    target = torch.ones(5, dtype=torch.long)
    assert precision(s, target, 0.61) == dict(accepted=1, correct=1, qualified=True)
    assert calibrate(dict(hand=s, brush=s), dict(hand=target, brush=target))[0] == 0.61
    assert calibrate(dict(hand=s, brush=s), dict(hand=target, brush=1 - target))[0] is None


def test_all_retained_groups():
    x = torch.randint(1, 255, (101, 48, 48), dtype=torch.uint8)
    a = group_tests(x, np.random.default_rng(73620))
    b = group_tests(x, np.random.default_rng(73620))
    assert torch.equal(a, b) and a.shape == (1024, 1, 48, 48)
