from collections import Counter
from hashlib import sha256
import numpy as np
import pytest
import torch
from radial import stream_ink_counts as mod
from research import count_stream_ink_positions as count
from test_stream_written_page import glyphs


def test_union_fold_identical_requests():
    rows = np.array([[456, 3, 3, 25, 2], [459, 3, 3, 27, 1], [462, 3, 2, 28, 1]])
    labels = np.array([[0, 1], [1, 2], [0, 0], [2, 2]])
    seq = np.array([0, 1, 2] * 3, dtype="<u4")
    table = np.zeros((8, 3, 2), dtype=np.int64)
    qs, targets, n = count.observe(table, [1, 2, 3], seq, labels, rows)
    assert n == 5 and qs[0] == qs[1] and qs[0] != qs[2]
    assert bytes(targets[0]) == sha256(seq[:2]).digest()
    full, out = count.outside(table)
    assert full.tolist() == [[2, 1], [1, 2], [2, 1]]
    for j in range(8):
        helper = Counter()
        for group, truth in zip(qs, ([0, 1, 2], [0], [2]), strict=True):
            if bytes(group)[0] % 8 != j:
                helper.update((i, int(i not in truth)) for i in range(3))
        assert out[j].tolist() == [[helper[i, 0], helper[i, 1]] for i in range(3)]


def test_table_physical():
    ink = mod.old.features(glyphs().cells, "ink").numpy()
    ink = np.concatenate([ink, ink], 0)
    keys, indices = count.canonical(ink)
    assert len(keys) >= 2
    totals = np.zeros((len(keys), 2), dtype=int)
    totals[0] = [1, 500]
    raw = mod.store_counts(keys, totals)
    assert len(raw) == 40
    state = mod.Ledger(raw)
    assert np.array_equal(state.encode(ink)[:, 256:], mod.signals(totals[indices]))
    with pytest.raises(ValueError):
        mod.Ledger(raw + raw)
    with pytest.raises(ValueError):
        mod.Ledger(raw[:-1])
    with pytest.raises(ValueError):
        mod.marks(ink + 0.0002)


def test_equal_start_and_increment():
    old = mod.old.Finder().eval()
    actor = mod.Finder(old.state_dict()).eval()
    assert sum(p.numel() for p in actor.parameters()) == 83138
    z = torch.rand(2, 10, 260)
    sizes = torch.tensor([6, 10])
    total = torch.tensor([9, 10])
    base = old(z[:, :, :256], sizes, total)
    assert torch.equal(actor(z, sizes, total), base)
    with torch.no_grad():
        actor.plane.offset.weight.normal_()
    assert not torch.equal(actor(z, sizes, total), base)
    actor.plane.enabled = False
    assert torch.equal(actor(z, sizes, total), base)
