from base64 import b64encode
from collections import Counter
import torch
from torch import nn
import pytest

from research.measure_stream_signed_ink import inventory, collisions, rows, work, review, pairs
from radial.stream_picture_check import pack
from radial.stream_visible_reply import DRAW, HALT


def test_blank_and_stamps():
    xs = torch.zeros(1, 3, 256, dtype=torch.uint8)
    xs[0, 1:, 33] = 133
    seq = dict(trace=[{"verb": x} for x in (DRAW, DRAW, DRAW, HALT)], png=b64encode(pack(xs)).decode())
    bank = Counter(inventory(seq))
    assert bank[bytes(256)] == 1 and sorted(bank.values()) == [1, 2]
    eye = nn.Sequential(nn.Linear(256, 2), nn.GELU(), nn.Linear(2, 1), nn.LayerNorm(1))
    with torch.no_grad():
        eye[2].weight.zero_()
        eye[0].weight.zero_()
        eye[0].weight[0, 33] = 1
    r = collisions(eye, bank)
    assert r["whites"] == 1 and r["shapes"] == 2 and r["occurrences"] == 3
    for a in r["representations"].values():
        assert a["local"] == dict(
            values=1, ambiguous_values=1, ambiguous_shapes=2, distinct_pairs=1, occurrences=3
        )
        assert a["linear"]["ambiguous_values"] == 0 and a["linear"]["occurrences"] == 0
    seq["trace"].pop(0)
    with pytest.raises(ValueError):
        list(inventory(seq))


def test_machine_collision():
    first = bytes(256)
    second = bytearray(first)
    second[0] = 1
    eye = nn.Sequential(nn.Linear(256, 1), nn.Identity())
    with torch.no_grad():
        eye[0].bias.fill_(1)
        eye[0].weight.fill_(0.05)
    rows_out = collisions(eye, Counter({first: 5, bytes(second): 3}))["representations"]
    assert rows_out["bfloat16"]["linear"]["distinct_pairs"] == 1
    assert rows_out["float32"]["linear"]["distinct_pairs"] == 0
    assert len(set(rows(torch.tensor([[0.0], [-0.0]])))) == 1


def test_adjacent_pairs():
    draw = torch.tensor([[1, 1, 0, 1], [0, 1, 0, 1], [1, 1, 1, 1]], dtype=torch.bool)
    assert pairs(draw, True).tolist() == [0, 1, 3, 5, 6, 7]
    assert pairs(draw, False).tolist() == [0, 5, 6, 7]


@pytest.mark.parametrize("sign", [-1, 1])
def test_signed_work(sign):
    eye = torch.tensor([[1.0, 0.0]])
    pen = sign * eye
    motor = torch.tensor([[1.0], [1.0], [-1.0]])
    old = ((motor @ pen).sigmoid() * 255.0).round().byte()
    left = torch.arange(2)
    result, again = work(left, left + 1, eye, pen, torch.zeros(2), motor, old)
    torch.testing.assert_close(old, again)
    stats = review(result)
    for key in ("binary64", "observed"):
        assert stats[key]["pairs"] == 1
        assert stats[key]["negative"] == int(sign < 0)
    assert (stats["max_duality_error"] == 0) == (sign == 1)
    assert review(result[:0])["adjacent"] == 0
