from hashlib import sha256
import numpy as np
import torch
from PIL import Image
import pytest

from equisymbol.visual_dialogue import site_estimator as e


def test_one_point_one_gradient():
    torch.manual_seed(1200426)
    m = e.Estimator(16, 4)
    x = torch.randn(3 * 4, 16, dtype=torch.bfloat16)
    target = torch.rand((13, 2))
    target /= target.sum(0)
    loss = m.objective(x, (3, 4), target)
    loss.backward()
    assert all(
        torch.isfinite(t.grad).all() and t.grad.norm() > 0 for t in m.parameters()
    )
    with pytest.raises(ValueError):
        m.estimate(x, (3, 4))
    law = m.eval().estimate(x, (3, 4))
    np.testing.assert_allclose(law.sum(0), [1.0, 1.0], rtol=5e-7)
    assert loss.item() == pytest.approx(-(np.log(law) * target.numpy()).sum() / 2)
    assert not np.array_equal(m.estimate(x, (4, 3)), law)
    with pytest.raises(ValueError):
        m(x, (2, 4))


def test_remainder_at_constant_logits():
    m = e.Estimator(4, 3).eval()
    with torch.no_grad():
        m.read.weight.zero_()
        m.read.bias.zero_()
    for n in (1, 53, 2048):
        a = m.estimate(torch.zeros(n, 4), (1, n))
        np.testing.assert_allclose(a[-1], [0.5, 0.5], rtol=1e-6)
        np.testing.assert_allclose(a[:-1], 0.5 / n, rtol=1e-6)


def test_wide_narrow_and_detail():
    for h in (1, 2, 3, 7, 23, 53, 97, 128, 768, 2560):
        for w in (1, 2, 7, 23, 80, 113, 768, 2560):
            for k in (1, 2, 7, 768):
                n = min(k, w * h)
                r = e.raster((h, w), n)
                assert (
                    len(r) == n
                    and tuple(sorted(set(r))) == r
                    and 0 <= min(r) <= max(r) < w * h
                )
    a = np.full((64, 64), 255, dtype=np.uint8)
    a[34:62:2, 35:61] = 0
    image = Image.fromarray(a)
    plan = e.choose("contrast", (2, 2), image=image, budget=2)
    assert plan.keep == (0, 3)
    assert e.details(image, (2, 2))[-1] > 0
    for arm in e.MODES:
        p = e.choose(
            arm, (2, 2), image=image, prediction=np.full((5, 2), 0.2), budget=3
        )
        assert len(p.keep) == (3 if arm in e.THIN else 4)
        if arm in ("mass", "response"):
            assert p.keep == (0, 1, 2)
    with pytest.raises(ValueError):
        e.Plan("grid", (2, 2), (0, 2, 1))


def test_weights(tmp_path):
    from safetensors.torch import save_file

    m = e.Estimator().eval()
    path = tmp_path / "model"
    save_file(m.state_dict(), str(path))
    sha = sha256(path.read_bytes()).hexdigest()
    t = e.load(path, sha, "cpu")
    x = torch.randn(7, 4096)
    assert np.array_equal(m.estimate(x, (7, 1)), t.estimate(x, (7, 1)))
    with pytest.raises(ValueError):
        e.load(path, sha[::-1], "cpu")
