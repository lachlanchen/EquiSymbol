"""Exact relations, image-only batches and checkpoint integrity."""

from __future__ import annotations
import hashlib
import torch
from torch.nn import functional as F
import pytest
from radial.ilm import miniature as mini, relations as rel
from safetensors.torch import save_file


@pytest.mark.parametrize("n", [3, 4, 5, 8, 256])
def test_diagonal_removed_and_no_permutation(n):
    z = F.normalize(torch.randn(n, 16), dim=1)
    matrix = z @ z.T
    expected = matrix[~torch.eye(n, dtype=torch.bool)].reshape(n, n - 1) * 12
    assert torch.equal(rel.neighbours(z), expected)


def test_same_shape_under_coordinates_and_identity():
    torch.manual_seed(641)
    x = F.normalize(torch.randn(15, 5), dim=1).requires_grad_()
    y = torch.cat((torch.zeros(15, 14), x.detach()), 1).requires_grad_()
    assert abs(rel.relation(x, y, "qwen").item()) < 1e-5
    assert rel.relation(x, y, "moved").item() > 0.1
    a = rel.relation(x, y.roll(1, dims=0), "native")
    b = rel.relation(x, y, "moved")
    assert torch.equal(a, b)
    b.backward()
    assert x.grad.norm() > 0.01 and y.grad is None
    with pytest.raises(ValueError):
        rel.neighbours(x[:2])


def test_gradient_matches_explicit_kl():
    torch.manual_seed(103)
    x = F.normalize(torch.randn(9, 6), dim=1).requires_grad_()
    ref = F.normalize(torch.randn(9, 17), dim=1)
    actual = rel.relation(x, ref, "native")
    expected = []
    for i in range(len(x)):
        ids = [j for j in range(len(x)) if j != i]
        target = F.softmax(12 * (ref[ids] @ ref[i]), 0)
        expected.append(F.kl_div(F.log_softmax(12 * (x[ids] @ x[i]), 0), target, reduction="sum"))
    trial = torch.stack(expected).mean()
    torch.testing.assert_close(actual, trial)
    grads = [torch.autograd.grad(c, x)[0] for c in (actual, trial)]
    torch.testing.assert_close(*grads)


def test_pairs_no_auxiliary_gradient_and_all_arms():
    torch.manual_seed(330)
    model = mini.Miniature()
    assert sum(p.numel() for p in model.parameters()) < 310224 / 2
    query, ref = torch.rand(2, 12, 32, 32)
    native = F.normalize(torch.randn(12, 128), dim=-1)
    for arm in rel.ARMS:
        model.zero_grad()
        loss, metrics = rel.objective(model, query, ref, native, arm)
        loss.backward()
        assert metrics.shape == (5,) and torch.isfinite(metrics).all()
        assert all(z.grad is not None and z.grad.isfinite().all() for z in model.parameters())
        if arm == "pairs":
            assert torch.equal(loss.detach(), metrics[0])
            parameters = tuple(model.parameters())
            before = tuple(p.grad.clone() for p in parameters)
            model.zero_grad()
            rel.objective(model, query, ref, native.flip(0), "pairs")[0].backward()
            assert all(torch.equal(p.grad, v) for p, v in zip(parameters, before))


def test_snapshot_and_affine_folding(tmp_path):
    net = mini.Miniature()
    with pytest.raises(ValueError):
        net.folded()
    q = torch.rand(23, 32, 32)
    net(q)
    path = tmp_path / "ink.safetensors"
    save_file(net.state_dict(), path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    z = net.eval()(q)
    torch.testing.assert_close(mini.load_encoder(path, sha)(q), z, rtol=0, atol=0)
    folded = mini.load_encoder(path, sha, fold=True)
    assert all(not m.training for m in folded.modules())
    torch.testing.assert_close(folded(q), z, atol=1e-6, rtol=1e-5)
    assert z.shape == (len(q), 64)
    with pytest.raises(ValueError):
        mini.load_encoder(path, "0" * 64)
    with pytest.raises(ValueError):
        folded.folded()
    with pytest.raises(ValueError):
        folded(q[:, :, :16])
