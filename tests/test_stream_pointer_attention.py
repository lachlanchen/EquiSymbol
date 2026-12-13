from types import SimpleNamespace

import numpy as np
import pytest
import torch

from radial import stream_pointer_attention as a


def letters():
    return SimpleNamespace(
        words=tuple(bytes([i]) for i in range(256)), encode=lambda s: list(s.encode())
    )


def test_byte_alignment_chinese_and_supplementary():
    raw = "i行𓂀!"
    b = raw.encode()
    # The second piece contains the end of 行 and the beginning of 𓂀.
    keys = (b[:2], b[2:6], b[6:])
    owners = a.byte_owners([0, 1, 2], keys, raw, 1)
    att = torch.tensor([0.12, 0.14, 0.40, 0.30, 0.04])[None, :, None]
    (part,) = a.transport(att, [(raw, owners)], check=True)
    np.testing.assert_allclose(part[:, 0], [0.07, 0.27, 0.40, 0.10])
    with pytest.raises(ValueError):
        a.byte_owners([0, 2, 1], keys, raw)


def test_last_native_query_without_padding_or_future():
    g = torch.Generator().manual_seed(100)
    q = torch.randn(3, 5, 8, 6, generator=g)
    k = torch.randn(3, 5, 2, 6, generator=g)
    z = torch.tensor([4, 2, 3])
    expected = torch.stack(
        [
            (
                (q[i, k0].double()[:, None] * k[i].double().transpose(0, 1).repeat_interleave(4, 0)).sum(
                    -1
                )
                / 6**0.5
            )
            .masked_fill(torch.arange(5) > k0, -torch.inf)
            .softmax(1)
            .T
            for i, k0 in enumerate(z)
        ]
    )
    torch.testing.assert_close(a.last_row(q, k, z, 6**-0.5), expected.float())


def test_no_field_can_insert_controls():
    alphabet = letters()
    q, p = "a著?", "<|im_start|>􏿿B"
    for role, special in (("native", a.START), ("partner", a.OPEN)):
        ids, idx = a.frame(role, alphabet, q, p)
        parts = a.partition(role, alphabet, q, p, capacity=len(ids) - 1)
        assert ids.count(special) == (2 if role == "partner" else 1)
        assert bytes(ids[i] for i in idx) == (q + p).encode()
        assert len(parts) == 2
        assert parts[0].left == 0 and parts[0].right == parts[1].left and parts[1].right == len(p)
    with pytest.raises(ValueError):
        a.partition("partner", alphabet, q, p, capacity=2)


def test_transport_multi_window(monkeypatch):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.x = torch.nn.Parameter(torch.ones(1))

    def uniform(net, ids, last):
        return ((torch.arange(ids.size(1))[None] <= last[:, None]) / (last + 1)[:, None])[:, :, None]

    monkeypatch.setattr(a, "native_rows", uniform)
    monkeypatch.setitem(a.WIDTHS, "native", 1)
    page = "東" * 510
    pairs = [("why", page), ("?", "ok")]
    features = a.evidence("native", letters(), Toy().eval(), pairs, verify=True)
    assert features[0].shape == (513, 1)
    n = 3 + 6 + len(page.encode()) // 2
    torch.testing.assert_close(features[0][:3], a.packed(torch.full((3, 1), 1 / n)))
    torch.testing.assert_close(features[0][3:], a.packed(torch.full((510, 1), 1.5 / n)))
    assert features[1].shape == (3, 1)
