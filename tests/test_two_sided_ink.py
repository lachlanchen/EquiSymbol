"""CPU fixtures for the actual two-axis parameters, hidden sites and optical decisions."""

import numpy as np
import pytest
import torch

from equisymbol import side_predictor as p, side_camera as lens
from research.two_sided_ink import course as src, train


@pytest.mark.parametrize("method", ("dense", "product"))
def test_no_self_every_position(method):
    torch.manual_seed(130)
    net = p.Reader(method, 9).eval()
    x = torch.tensor([[0, 1, 8, 3, 9, 9, 7, 100, 142, 481, 3333, 11]])
    whole = net(x)
    assert torch.isneginf(whole[..., 9]).all()
    for i in range(x.shape[-1]):
        y = x.clone()
        y[:, i] = (y[:, i] + 111) % p.N
        other = net(y)
        torch.testing.assert_close(other[:, i], whole[:, i], rtol=0, atol=0)
        assert not torch.equal(other, whole)
    torch.testing.assert_close(net.cache()(x), whole, rtol=0, atol=0)
    assert net.lookup is not None
    net.train()
    assert net.lookup is None
    pos = torch.tensor([[0, 4, 8]])
    z = net(x, pos)
    torch.testing.assert_close(z, whole[:, [0, 4, 8]], rtol=2e-4, atol=1e-5)
    z[0, :, 23].sum().backward()
    assert all(
        v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters()
    )


def test_factor_map_exact_mathematics():
    torch.manual_seed(233)
    dense = p.Codes("dense")
    product = p.Codes("product")
    r, c = product.rows, product.columns
    torch.testing.assert_close(r @ r.T, torch.eye(p.H))
    torch.testing.assert_close(c @ c.T, torch.eye(p.W))
    with torch.no_grad():
        dense.weight.copy_(p.product_coefficients(product.left, product.right))
        torch.testing.assert_close(product(), dense(), rtol=1e-4, atol=3e-7)
        for i, j in [(0, 0), (32, 41), (127, 63)]:
            code = torch.outer(r[i], c[j])
            torch.testing.assert_close(
                code.flatten() @ dense.weight.flatten(0, 1), dense()[i * p.W + j]
            )
    assert sum(k.numel() for k in product.parameters()) == (128 + 64) * 192
    assert dense.weight.numel() == p.N * 192


def test_uniform_target_strata():
    v = torch.arange(4 * 64).reshape(4, -1)
    result = []
    for _ in range(2):
        y, columns = train.probes(v, 14, torch.Generator().manual_seed(76))
        assert torch.equal(columns // 4, torch.arange(16).expand(4, 16))
        assert y[0, 14] == 14 and (y != v).any()
        result.append(y)
    assert torch.equal(*result)
    assert train.rate(49, 1000) == 0.001 and train.rate(999, 1000) == pytest.approx(
        0.0001
    )


def test_equal_decisions_and_margins():
    rng = np.random.default_rng(200)
    for dtype in (np.float32, np.float64):
        src = rng.integers(p.N - 1, size=71)
        r, c = [rng.uniform(-15, 0, (len(src), n)).astype("f4") for n in (p.H, p.W)]
        z = rng.uniform(-20, 20, (len(src), p.N)).astype(dtype)
        z[:, -1] = -np.inf
        got = lens.choose(src, (r, c), z, p.N - 1)
        for x, i in enumerate(src):
            u, v = divmod(i, p.W)
            a = np.rint(np.maximum(0, r[x, u] - r[x]) * 4096)
            b = np.rint(np.maximum(0, c[x, v] - c[x]) * 4096)
            penalty = np.rint(np.minimum(6.0, z[x].max() - z[x]) * 4096)
            y = (a[:, None] + b).ravel() + penalty
            y[-1] = np.inf
            assert got[x] == (i if y[i] == y.min() else y.argmin())
    orig = np.array([17, 17, 17])
    f = [np.zeros((3, i), np.float32) for i in (p.H, p.W)]
    f[1][0, 2] = -6
    f[1][1, 2] = -5.999
    z = np.zeros((3, p.N))
    z[:, 2] = 8
    z[2, 1] = 8
    z[:, 6] = -np.inf
    assert list(lens.choose(orig, f, z, 6)) == [17, 2, 1]


def test_frozen_holes_survive():
    orig = np.array([3, 4, 96 + 333, 96 + 6, 96 + 7, 1], dtype="i2")
    fields = [np.zeros((len(orig), j), np.float32) for j in (p.H, p.W)]

    class Prefer:
        hole = 6

        @staticmethod
        def logits(words):
            x = np.zeros((len(words), p.N))
            x[:, 8] = 50
            x[:, 6] = -np.inf
            return x

    got = lens.repair(orig, fields, 102, {"counts": Prefer()})["counts"]
    assert list(got) == [3, 4, 104, 102, 104, 1]


def test_exact_screen_adversarial_buckets(monkeypatch):
    rng = np.random.default_rng(68)
    x = rng.integers(0, p.N, (109, 64), dtype="<u2")
    held = [list(map(int, x[i, 23:46])) for i in range(0, len(x), 7)]
    monkeypatch.setattr(src.Screen, "bits", 1)
    check = src.Screen(held)
    assert np.array_equal(check.reject(x), np.arange(len(x)) % 7 == 0)
    assert all(check.literal(v) == d for v, d in zip(x, check.reject(x), strict=True))


def test_backoff_and_missing_adjacency(monkeypatch):
    monkeypatch.setattr(lens, "N", 5)
    un = np.array([5, 1, 0, 0, 2])
    bi = np.zeros((5, 5), dtype=np.int32)
    bi[0, 1] = 6
    bi[4, 1] = 11
    bi[1, 0] = 2
    counts = lens.Counts(un, bi, 3)
    scores = counts.logits([0, 2, 1, 3, 4])
    assert np.isneginf(scores[:, 3]).all()
    assert np.allclose(np.exp(scores[4]), counts.base)
    expected = (
        (6 + 64 * counts.base[1])
        / (6 + 64)
        * (64 * counts.base[1])
        / (6 + 11 + 64)
        / counts.base[1]
    )
    assert np.isclose(np.exp(scores[1, 1]), expected)
    assert np.array_equal(scores[1], counts.logits([0, 1, 1, 3, 4])[1])


def test_group_selection_and_independent_draws(monkeypatch):
    from research.two_sided_ink import emit as e, grade as grade, check as check

    monkeypatch.setattr(e, "GROUPS", {k: 7 for k in e.GROUPS})
    rows = []
    for k, n in e.GROUPS.items():
        for m in e.MODES:
            for i in range(n):
                for face in ("a", "b"):
                    success = k != "displaced" and (m in ("dense", "product") or i == 1)
                    events = [
                        dict(
                            exact=success,
                            f1=float(success),
                            delivered=True,
                            readable=True,
                            learned=False,
                        )
                        for _ in range(2)
                    ]
                    rows.append(
                        dict(
                            group=k,
                            mode=m,
                            i=i,
                            view=face,
                            events=events,
                            changed=False,
                            edits=int(not success),
                            marks=20,
                            seconds=0.0,
                            opened=0.0,
                            placed=None,
                            replies=[m, m],
                            both=success,
                        )
                    )
    summary, diff = grade.effects(rows)
    assert grade.decide(summary, diff)["selected"] == "product"
    pairs = {(r["group"], r["mode"], r["i"], r["view"]): r for r in rows}
    n, delta = check.estimates(pairs, summary, diff)
    assert delta < 1e-11 and n == 168
    assert check.text_credits("Lin Y.", ["Y. Lin"], "en") == (False, 1.0)
    assert check.text_credits("写 字", ["写字"], "zh") == (True, 1.0)


def test_styled_occurrence():
    from research.two_sided_ink import grade

    rec = {"passage": "前 后\n前后"}
    frame = grade.centres(rec["passage"], "basic", True)
    x, y = frame["boxes"][0]
    e = {
        "group": "story",
        "view": "basic_original",
        "events": [
            dict(
                stop="complete",
                word=None,
                answer={"text": "前"},
                boxes=[[x - 1, y - 1, x + 1, y + 1]],
            )
        ]
        * 2,
    }
    assert grade.placed(e, rec, [[(0, 1)], [(4, 5)]]) == [True, False]


def test_labels_and_support():
    from research.two_sided_ink import seal
    from collections import Counter

    v = np.zeros((4, 9), "<i4")
    v[-1, 0] = -1
    v[0, :5] = 2
    v[1, :5] = 100
    v[2, :5] = 137
    v[1, 3] = 121
    v[1, 7] = lens.LIMIT - 1
    out = Counter()
    seal.inspect(v.tobytes(), 137, out)
    assert out["grid"] == 1 and out["dense_moves"] == 1
    v[1, 7] = lens.LIMIT
    with pytest.raises(AssertionError):
        seal.inspect(v.tobytes(), 137, out)
    v[1, 7] = 0
    v[2, 1] = 138
    with pytest.raises(AssertionError):
        seal.inspect(v.tobytes(), 137, out)


def test_real_camera_grid_shapes_and_reference_search():
    from research.two_sided_ink import lines

    gap = 8123
    r = np.random.default_rng(73)
    z = r.normal(size=(8, p.N)).astype("f4")
    z[:, gap] = -np.inf
    eyes = [r.normal(size=(8, k)).astype("f4") for k in (p.H, p.W)]
    ids = r.integers(0, 4000, 8)
    assert np.array_equal(
        lines.exhaustive(ids, eyes, z, gap), lens.choose(ids, eyes, z, gap)
    )
