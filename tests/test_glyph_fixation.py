import pytest
import torch
from research.glyph_fixation.attention import distribution, score, observe


def test_posterior():
    torch.manual_seed(21)
    x = torch.randn(7, 11, 3, requires_grad=True, dtype=torch.double)
    y = torch.tensor([[20.0, 15.0]], dtype=torch.double).repeat(7, 1)
    e = score(x, y)
    p, k = distribution(x, y)
    post = (p + k).softmax(-1)
    (d,) = torch.autograd.grad(e.sum(), x)
    torch.testing.assert_close(d[:, :, 0], p.exp() - post)
    assert torch.autograd.gradcheck(score, (x, y), fast_mode=True)


def test_alias_penalty():
    x = torch.tensor([[[5.0, 0.0, 0.0], [0.0, -1.0, 0.0]]], dtype=torch.double)
    y = torch.tensor([[4.0, 16.0]], dtype=torch.double)
    assert abs(float(score(x, y))) < 1e-14
    x[:, :, 0] = 0.0
    assert abs(float(score(x, y))) < 1e-14
    x[0, 1, 1] = 0.0
    assert float(score(x, y)) > 0.5


def test_tail_and_cut():
    x = torch.zeros(1, 2, 3)
    xy = torch.tensor([[4.0, 16.0]])
    report = observe(x, xy)
    assert report["majority"] == report["certified"] == 0
    x[0, 1, 1] = -1.0
    assert observe(x, xy)["certified"] == 1
    assert observe(x, xy, probes=1)["certified"] == 0
    with pytest.raises(ValueError):
        distribution(x, xy[0])


def test_bound_tightness():
    x = torch.zeros(2, 16, 3, dtype=torch.double)
    x[:, :, 1] = -torch.arange(16)
    x[:, 8:, 1] += 1
    x[:, 8:, 0] = torch.tensor([[0.0], [-0.25]])
    report = observe(x, torch.tensor([[4.0, 16.0], [4.0, 16.0]]), probes=16)
    assert report["certified"] == report["majority"] == 1


def test_paired_intervals():
    from research.glyph_fixation import study as s, grade, check

    rows = []
    for e in s.h.BOOKS:
        for pair in range(24):
            for sign in range(2):
                for face in ("standard", "camera"):
                    for k in ("pair", "direct"):
                        for lang in (
                            ("en", "zh") if k == "pair" else ("en", "zh", "glyph")
                        ):
                            values = {
                                m: {
                                    sc: dict(complete=pair < 17 + j)
                                    for sc in grade.SCOPES
                                }
                                for j, m in enumerate(s.MODELS)
                            }
                            rows.append(
                                dict(
                                    i=len(rows),
                                    language=lang,
                                    face=face,
                                    pair=pair,
                                    subject=2 * pair + sign,
                                    edition=e,
                                    kind=k,
                                    values=values,
                                )
                            )
    tables = {}
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draws = np.hstack([rng.integers(j, j + 24, (10000, 24)) for j in (0, 24)])
    for sc in grade.SCOPES:
        tables[sc] = {}
        for k in grade.GROUPS:
            _, arr = grade.assignments(rows, sc, k)
            assert arr.shape == (5, 48, {"direct": 8, "reversal": 2}.get(k, 4))
            scores = dict(zip(s.MODELS, arr))
            tables[sc][k] = dict(
                n=arr[0].size,
                correct={n: int(v.sum()) for n, v in scores.items()},
                differences={
                    i + "_" + j: grade.contrast(scores[i], scores[j], draws)
                    for i, j in grade.COMPARE
                },
            )
    assert check.recount(rows, tables) == 50
