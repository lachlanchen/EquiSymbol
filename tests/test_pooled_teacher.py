"""Test correspondence, causal prefixes and projections without fitted teacher access."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from research.pooled_reader import index, teacher
from research.pooled_reader.unicode_check import final_bytes


def test_identical_bytes_and_different_pieces():
    text = "peel鈴𠮷!𰻞"
    out = text.encode("utf8")
    # Deliberately straddle a character and two different words with a single piece.
    ends = (0, 4, 6, 8, 12, 13, len(out))
    words = [out[i:j] for i, j in zip(ends, ends[1:])]
    v = SimpleNamespace(words=words, encode=lambda s: tuple(range(len(words))))
    indexes, idx = index.align(text, v)
    assert len(indexes) == len(words)
    assert idx.tolist() == [0] * 4 + [2, 3, 3, 5]
    assert np.array_equal(idx, final_bytes(out, np.array(list(map(len, words)))))
    with pytest.raises(UnicodeDecodeError):
        final_bytes(out[:-1], np.array([len(out) - 1]))


def test_respect_question_seam_and_order(tmp_path):
    abc = tuple(bytes([i]) for i in range(256))
    letters = SimpleNamespace(words=abc, encode=lambda s: tuple(s.encode("utf8")))
    cases = [(0, 8, "How?", "涂字"), (0, 15, "Which page?", "Image!"), (1, 1, "什麼", "頁")]
    summary = index.index(tmp_path, cases, letters)
    rows = np.fromfile(tmp_path / "rows", index.DTYPE)
    ids = np.fromfile(tmp_path / "pieces", "<u4")
    seen = []
    for order, n in teacher.batches(rows):
        at, mask, calls = teacher.page(rows, order, n, ids)
        seen.extend(at.tolist())
        assert not calls[~mask].any()
        for j, k in enumerate(order):
            assert bytes(calls[j, mask[j]].tolist()).decode() == cases[k][2] + "\n" + cases[k][3]
    assert sorted(seen) == list(range(summary["pieces"]))


def test_shortened_real_qwen_implementation_and_independent_hooks():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    torch.manual_seed(47)
    config = Qwen3VLTextConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=20,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        rope_scaling={"rope_type": "default", "mrope_section": [6, 5, 5]},
    )
    config._attn_implementation = "sdpa"
    model = Qwen3VLTextModel(config).eval().requires_grad_(False)
    ids = torch.randint(1, 32, (5, 13))
    initial = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    expect = initial.hidden_states
    net = teacher.Prefix(model)
    result = net(ids)
    assert net.live < net.full
    assert result.shape == (5, 13, 128)
    for slot, k in enumerate([8, 18]):
        norm = F.layer_norm(expect[k], (64,)).clamp(-5, 5)
        y = F.normalize(norm, dim=-1) @ net.signs[slot]
        torch.testing.assert_close(y, result[:, :, 64 * slot : 64 * (slot + 1)])
    torch.testing.assert_close(result[2:3, :9], net(ids[2:3, :9]), atol=2e-5, rtol=2e-5)
    serialized, stats = teacher.inspect(result, np.ones((5, 13), dtype=bool))
    assert stats[1] < 0.005 * stats[0] and serialized.dtype == torch.int8
    net.close()
    assert not any(x._forward_hooks for x in model.layers)
