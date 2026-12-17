"""Training-only instructor probes do not require a checkpoint or held articles."""

from types import SimpleNamespace
import numpy as np
import torch
from research.question_change import teacher as h, targets as t, align as a, paths as d


def packed():
    rng = np.random.default_rng(3824)
    tab = np.zeros(120, dtype=a.TABLE)
    width = rng.integers(17, 128, len(tab))
    start = rng.integers(4, 8, len(tab))
    pairs = np.arange(68).reshape(-1, 2)
    pair_ok = np.arange(len(pairs)) % 3 != 0
    for x, y in pairs[pair_ok]:
        width[y] = width[x] - start[x] + start[y]
    tab["width"] = width
    tab["first"] = start
    tab["at"] = width.cumsum() - width
    tab["keep"] = 1
    tab["keep"][pairs[~pair_ok, 0]] = 0
    stream = np.zeros(width.sum(), a.PIECE)
    stream["left"] = -1
    stream["right"] = -1
    stream["id"] = 2
    for i, r in enumerate(tab):
        p = stream[int(r["at"]) + int(start[i]) : int(r["at"]) + int(width[i]) - 1]
        p["left"] = np.arange(len(p))
        p["right"] = p["left"] + 1
        p["id"] = p["left"] + 7
    return tab, stream, pairs, pair_ok


def test_batch():
    tabs, stream, pairs, ok = packed()
    batches = h.plan(tabs, pairs, ok)
    assert h.signature(batches) == h.signature(h.plan(tabs, pairs, ok))
    for b in batches:
        p = h.tensorize(tabs, stream, b)
        assert len(p) == len(b.indices)
        for i, r in enumerate(tabs[b.indices]):
            assert np.all(p["id"][i, : r["width"]] > 1)
            assert np.all(p["id"][i, r["width"] :] == 1)
        assert np.array_equal(b.indices[: 2 * len(b.pairs)], pairs[b.pairs].ravel())
    assert set(np.concatenate([b.pairs for b in batches])) == set(np.flatnonzero(ok))


def test_invoke():
    tabs, stream, pairs, ok = packed()

    class M:
        def roberta(self, input_ids, attention_mask, return_dict):
            x = torch.zeros((*input_ids.shape, 1024))
            assert torch.equal(attention_mask, input_ids != 1)
            x[..., 0] = input_ids.float()
            x[..., 1] = torch.arange(len(input_ids))[:, None] * input_ids
            return SimpleNamespace(last_hidden_state=x)

        def qa_outputs(self, h):
            return torch.stack([h[..., 0], -h[..., 0]], -1)

    for b in h.plan(tabs, pairs, ok):
        codes, probs, fraction, z = h.invoke(b, tabs, stream, M(), t.frame())
        assert codes.shape == (len(b.indices), 64)
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        assert np.all(fraction > 0)
        if z:
            chosen, change = z
            assert change.shape == (len(b.pairs), 32, 128)
            assert np.all(np.linalg.norm(change, axis=(1, 2)) > 0)
            assert np.all(change[chosen < 0] == 0)


def test_full_audit(monkeypatch):
    monkeypatch.setattr(d, "COUNT", 4)
    monkeypatch.setattr(d, "PAIRS", 2)
    ix = np.zeros(4, d.INDEX)
    ix["p"] = 10
    ix["q"] = 5
    ix["address"] = np.arange(4)
    ix["count"] = 1
    ix["group"] = [0, 0, 1, 1]
    sites = np.array([96, 192, 96, 192], dtype=np.uint32)
    pairs = np.arange(4).reshape(-1, 2)
    routes = np.stack([sites, sites[::-1], sites[::-1]], 1).astype(np.int32)
    prob = np.array([[0.4, 0.35, 0.25]] * 4, dtype=np.float32)
    fraction = np.ones(4) * 0.85
    addr = np.array([[1, 2]] * 2)
    w = np.ones((2, 2, 128), dtype=np.float32)
    w[:, 1] *= -1
    s = h.audit((routes, prob, fraction, addr, w), ix, sites, pairs, np.ones(2, bool), np.ones(4, bool))
    assert s["qualified"] and s["overall"]["top"] == 4 and s["overall"]["pooled"] == 0
    assert s["overall"]["first"] == 0 and s["changes"]["pairs"] == 2
