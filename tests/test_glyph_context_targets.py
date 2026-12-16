"""Scenes with known correspondence or known absence of information."""

from collections import defaultdict
from itertools import combinations
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from research.glyph_context import addresses as admission, tower, correlation as cc


def test_bytes():
    bank = np.zeros((4, 256), dtype="u1")
    bank[2, 0] = 1
    bank[3, -1] = 1
    unit = (bank / 255).astype("<f2")
    extra = bank.copy()
    extra[1, 35] = 254
    inputs = (extra / 255).astype("<f2")
    raw, (left, right) = admission.join(unit, inputs)
    assert len(raw) == 5 and left[0] == right[0] == 0 and left[1] > 0
    assert left[2] == right[2] and right[3] == left[3] != right[2]
    assert np.array_equal(raw[left], bank)
    assert np.array_equal(raw[right], extra)
    unit[2, 2] = 0.0001
    with pytest.raises(ValueError):
        admission.pixels(unit)


def test_grouping_full_fields():
    rng = np.random.default_rng(125)
    for n in (2, 25, 65, 130, 936, 960):
        q = 1 + n // 3
        ids = rng.integers(1, 20, n, dtype="<u2")
        slots = defaultdict(list)
        for j, tile in enumerate(ids):
            slots[j >= q, tile].append(j)
        ix, perm, sizes = admission.group(ids, q)
        assert sorted(sizes) == sorted(map(len, slots.values()))
        assert len(set(ix)) == len(slots)
        assert sorted(perm) == list(range(n))
        for v in slots.values():
            assert len({ix[j] for j in v}) == 1
            assert list(perm[v]) == v[len(v) // 2 :] + v[: len(v) // 2]
    with pytest.raises(ValueError):
        admission.group(ids, 0)


def test_projection_scatter_and_gradient():
    ids = torch.tensor([[3, 3, 1, 5, 3, 2], [2, 3, 2, 1, 3, 3]])
    good = torch.tensor([[1, 1, 1, 1, 0, 1], [1, 1, 1, 0, 1, 1]], dtype=torch.bool)
    data = torch.randn(2, 6, 8, dtype=torch.float64, requires_grad=True)
    delta, repeated = cc.center(data, ids, good)
    assert repeated.tolist() == [[1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1]]
    energy = torch.zeros(8, 8, dtype=torch.float64)
    for x, k, m in zip(data, ids, good):
        for i in set(k[m].tolist()):
            items = x[(k == i) & m]
            for a, b in combinations(items, 2):
                energy = energy + torch.outer(a - b, a - b) / len(items)
    y = delta.flatten(0, 1)
    torch.testing.assert_close(energy, y.T @ y)
    torch.testing.assert_close(cc.center(delta, ids, good)[0], delta)
    nuisance = torch.randn(2, 6, 8, dtype=torch.float64).gather(1, ids[..., None].expand_as(data))
    torch.testing.assert_close(cc.center(data + nuisance, ids, good)[0], delta)
    delta.square().sum().backward()
    torch.testing.assert_close(data.grad, 2 * delta)


def test_known_correlations():
    c = np.diag([0.6, 0.9, 0.75])
    c = np.block([[np.eye(3), c], [c, np.eye(3)]])
    b = cc.fit(c, 3, 3)
    assert np.allclose(b["canonical"], [p / (1 + cc.RIDGE) for p in (0.9, 0.75, 0.6)])
    stat = cc.correlation(b, c)
    assert np.allclose(stat["each"], [0.9, 0.75, 0.6])
    assert np.allclose(np.diag(b["shared"].T @ c @ b["shared"]), 1)
    with pytest.raises(ValueError):
        cc.fit(c * 0, 3, 3)


def test_pages_are_independent():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    torch.manual_seed(29)
    spec = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=64,
        num_heads=4,
        intermediate_size=128,
        out_hidden_size=128,
        num_position_embeddings=256,
        deepstack_visual_indexes=[0],
    )
    spec._attn_implementation = "sdpa"
    source = Qwen3VLVisionModel(spec).eval().requires_grad_(False)
    net = tower.Tower(source, (1, 2))
    for size in (64, 192, 960):
        ink = torch.randint(0, 256, (2, size, 256), dtype=torch.uint8)
        packed = net.forward(ink)
        original = net.original(ink)
        for a, b in zip(packed, original, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        ink[1].zero_()
        for a, b in zip(net.forward(ink), original, strict=True):
            torch.testing.assert_close(a[0], b[0], atol=1e-5, rtol=1e-5)
        valid = np.ones((len(ink), size), bool)
        fixed, stats = tower.quantize(net.project(packed), valid)
        assert fixed.shape == (2, size, 64) and np.isfinite(stats.tolist()).all()


def test_permutation_against_independent_image_packing():
    rng = torch.Generator().manual_seed(332)
    for h in (2, 8, 16, 30):
        ink = torch.randint(256, (2, 32 * h, 256), generator=rng, dtype=torch.uint8)
        ref, grid = tower.source.processor_plane([tower.page(p) for p in ink])
        indices, inv = tower.layout(32 * h)
        assert torch.equal(indices[inv], torch.arange(h * 32))
        assert torch.equal(grid, tower.grid(ink))
        actual = tower.pixels(ink, indices)
        torch.testing.assert_close(ref, actual)
        # The older helper multiplies by a rounded reciprocal. At ink=128
        # that crosses a bfloat16 rounding boundary. Rebuild the palette
        # using the publisher's normalization before any reduced precision.
        ink_back = ((1 - ref) * 127.5).round().long()
        expected = torch.tensor([(127.5 - n) / 127.5 for n in range(256)])
        assert torch.equal(ink.index_select(1, indices).reshape(-1, 256).long(), ink_back[:, :256])
        assert torch.equal(expected[ink_back].bfloat16(), actual.bfloat16())
        diff = ref.bfloat16() != actual.bfloat16()
        assert torch.all(ink_back[diff] == 128)


def test_covariance_and_codes():
    rng = np.random.default_rng(602902)
    records = []
    groups = []
    rotated = []
    n = 0
    for i in range(284):
        m = i % 66 + 31
        row = np.zeros(1, dtype=admission.index.DTYPE)
        row["first"] = n
        row["total"] = m
        row["group"] = i % 3
        ids = rng.integers(1, 12, m, dtype="<u2")
        where, perm, _ = admission.group(ids, 18)
        records.append(row)
        groups.extend(where)
        rotated.extend(perm)
        n += m
    rows = np.concatenate(records)
    shift = np.array(rotated, "<u2")
    cluster = np.array(groups, "<u2")
    held = (np.arange(len(rows)) % 7 == 0).astype("u1")
    ids = np.arange(n, dtype="i4")
    generation = torch.Generator().manual_seed(28)
    picture = torch.randint(-50, 50, (n, 64), dtype=torch.int8, generator=generation)
    spoken = torch.randint(-50, 50, (n, 128), dtype=torch.int8, generator=generation)
    spoken[:, :32] = picture[:, 10:42]

    def frames():
        return cc.parts(rows, ids, cluster, shift, held, "cpu")

    basis, report = cc.scatter(frames, picture, spoken, "cpu")
    assert report["excluded"]["minimum"] > 0.99 and report["control"]["mean"] < 0
    with tempfile.TemporaryDirectory() as td, mock.patch.object(cc, "CACHE", Path(td) / "f"):
        result = cc.encode(frames, picture, spoken, basis, n, "cpu")
        assert result["shared"]["relative_square_error"] < 0.003
        assert result["text"]["relative_square_error"] < 0.003
        codes = np.fromfile(cc.CACHE, dtype="i1").reshape(-1, 64)
        local = np.arange(n) - np.repeat(rows["first"], rows["total"].astype("i8"))
        assert not codes[shift == local].any()
