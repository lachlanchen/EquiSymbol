from hashlib import sha256
from itertools import product
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from radial.ilm.pointer_update import Moments, Relative, bind, encode, solve, root_pair
from radial.ilm.refinement import Refinement


def test_keys_have_equal_weight_per_drawing_and_lose_only_page_offsets():
    gen = torch.Generator().manual_seed(42)
    q = torch.randn(3, 4, 3, generator=gen, dtype=torch.float64)
    k = torch.randn(3, 5, 4, generator=gen, dtype=torch.float64)
    active = torch.tensor([[1, 0, 0, 1], [0, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    allowed = torch.tensor([[1, 0, 0, 0, 0], [1, 0, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
    moments = Moments("cpu", 3, 4)
    for i in range(3):
        moments.add(q[i : i + 1], k[i : i + 1], active[i : i + 1], allowed[i : i + 1])
    x, y = moments.matrices()
    assert int(moments.n) == 3
    reference = q[active & allowed.any(1)[:, None]]
    assert torch.allclose(x, reference.T @ reference / 3)
    rows = k[1][allowed[1]]
    independent = sum(torch.outer(a - b, a - b) for a, b in product(rows, repeat=2)) / (
        2 * len(rows) ** 2 * 3
    )
    assert torch.allclose(y, independent)
    other = Moments("cpu", 3, 4)
    other.add(q, k + torch.tensor([1, 2, -3.0])[:, None, None], active, allowed)
    assert all(torch.allclose(a, b) for a, b in zip((x, y), other.matrices()))
    altered = Moments("cpu", 3, 4)
    altered.add(q + 4, k, active, allowed)
    assert not torch.allclose(altered.matrices()[0], x)


def test_weighted_solution_reverses_plain_rank_one_choice():
    matrix = torch.diag(torch.tensor([4.0, 1.0], dtype=torch.double))
    p = torch.diag(torch.tensor([1.0, 25.0]))
    q = torch.eye(2)
    first, r, stats = solve(matrix, p, q, 1)
    assert torch.allclose(first.T @ r, torch.diag(torch.tensor([0.0, 1.0])), atol=1e-6)
    assert stats["rounded_tail"] == pytest.approx(stats["tail"], abs=1e-8)
    a, pinv, _ = root_pair(p)
    b, _, _ = root_pair(q)
    assert torch.allclose(a @ pinv, torch.eye(2, dtype=torch.double))
    U = torch.tensor([[1.0, 0.2], [-0.1, 1.0], [0.2, 0.3]], dtype=torch.double)
    xx = U.T @ U
    yy = torch.tensor([[1.0, 0.5], [0.5, 2.0]], dtype=torch.double)
    left, right, s = solve(matrix, xx, yy, 1)
    err = matrix - left.double().T @ right.double()
    xx += torch.eye(2, dtype=torch.double) * xx.trace() * 5e-6
    yy += torch.eye(2, dtype=torch.double) * yy.trace() * 5e-6
    # Enumerate the full Cartesian product, using neither the eigenbasis nor SVD.
    scores = torch.linalg.cholesky(xx).T @ err @ torch.linalg.cholesky(yy)
    assert float(scores.square().sum()) == pytest.approx(s["tail"], rel=1e-7)
    assert float((a @ (matrix - first.T.double() @ r.double()) @ b).square().sum()) < 25


def test_moment_guards():
    m = Moments("cpu")
    with pytest.raises(ValueError):
        m.matrices()
    for bad in [torch.zeros(3, 3), torch.ones(2, 3), torch.diag(torch.tensor([-12.0, 1.0]))]:
        with pytest.raises(ValueError):
            root_pair(bad)
    for bad in [True, 0, -1, 3, 1.5]:
        with pytest.raises(ValueError):
            solve(torch.eye(2), torch.eye(2), torch.eye(2), bad)


def test_relative_scores_bind_existing_storage_and_reject_a_wrong_schema(tmp_path):
    torch.manual_seed(11)
    model = SimpleNamespace(start=nn.Linear(384, 128, bias=False), slots=nn.Linear(256, 256, bias=False))
    a, b = model.start.weight.detach(), model.slots.weight.detach()[:128]
    gate, offset = torch.rand(1, 384), torch.randn(1)
    h = Refinement(gate, offset, a, b)
    small = Refinement(gate, offset, torch.randn(4, 384), torch.randn(4, 256))
    q = torch.randn(2, 6, 384)
    p = torch.randn(2, 9, 256)
    common, old = h.logits(q, p)
    _, new = small.logits(q, p)
    assert torch.allclose(
        old * 128**0.5, model.start(q) @ model.slots(p)[:, :, :128].transpose(1, 2), atol=1e-5
    )
    for label, head, target in [
        ("shared", h, old),
        ("absolute", small, new),
        ("relative", small, old + new),
    ]:
        raw = encode(head, label)
        path = tmp_path / label
        path.write_bytes(raw)
        pin = sha256(raw).hexdigest()
        ready = bind(model, path, pin)
        actual, logits = ready.logits(q, p)
        assert torch.equal(actual, common) and torch.equal(logits, target)
        if label == "shared":
            assert ready.left.data_ptr() == a.data_ptr() and ready.right.data_ptr() == b.data_ptr()
            assert len(raw) < 2048
        if label == "relative":
            assert isinstance(ready, Relative)
            assert ready.first.data_ptr() == a.data_ptr() and ready.second.data_ptr() == b.data_ptr()
            assert ready.export() == raw
        with pytest.raises(ValueError):
            bind(model, path, pin[1:])
        with pytest.raises(ValueError):
            Refinement.load(path, pin)
        assert len(raw) < 13000
    with pytest.raises(ValueError):
        encode(small, "shared")
    path.write_bytes(h.export())
    with pytest.raises(ValueError):
        bind(model, path, sha256(path.read_bytes()).hexdigest())
