from types import SimpleNamespace
from itertools import product
import numpy as np
import pytest
import torch
from safetensors.torch import save
from research.paper_links.train import SEED
from equisymbol import article, paper_routes, paper_index
from equisymbol import paper_interaction as link


def test_null_is_local_and_common_terms_cancel():
    torch.manual_seed(70)
    z = torch.randn(3, 7, 40, dtype=torch.float64)
    u = link.contextual(z)
    assert torch.equal(u, link.contextual(u))
    assert torch.equal(u[..., 15:39], z[..., 15:39])
    assert torch.count_nonzero(u[..., list(link.DIRECT)]) == 0
    model = link.Interaction().double()
    assert torch.equal(model(u, None, None)[0], torch.zeros_like(z[..., 0]))
    score = model(z, None, None)[0]
    raw = model.local(z * model.scale).squeeze(-1)
    base = model.local(u * model.scale).squeeze(-1)
    torch.testing.assert_close(score, raw - base)
    moved = 2 * z[..., 15].cos() + z[..., 21] * z[..., 34]
    torch.testing.assert_close(score, (raw + moved) - (base + moved))
    with pytest.raises(ValueError):
        link.contextual(z[..., :39])


def test_derivative_and_padded_entries():
    torch.manual_seed(724)
    net = link.Interaction().double()
    x = torch.randn(2, 3, 40, dtype=torch.double, requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    weights = torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.7, 0.1]], dtype=x.dtype)
    a, _ = paper_routes.objective(net, x, None, None, mask, weights)
    u = x * net.scale
    null = u.clone()
    null[..., list(link.DIRECT)] = 0
    b = (net.local(u) - net.local(null)).squeeze(-1)
    nll = -torch.log_softmax(b.masked_fill(~mask, -torch.inf), dim=-1).masked_fill(
        ~mask, 0
    )
    target = (nll * weights).sum(-1).mean()
    g1 = torch.autograd.grad(a, (x, *net.parameters()))
    g2 = torch.autograd.grad(target, (x, *net.parameters()))
    for p, q in zip(g1, g2, strict=True):
        torch.testing.assert_close(p, q, atol=1e-13, rtol=1e-13)
    assert torch.count_nonzero(g1[0][0, 2]) == 0
    assert g1[-1].abs().max() < 2e-15


def test_limits_clone_and_all_scores(tmp_path):
    import hashlib

    torch.manual_seed(SEED)
    parent = paper_routes.Predictor(False)
    torch.manual_seed(SEED)
    new = link.Interaction()
    raw = save(new.state_dict())
    assert (
        raw == save(parent.state_dict())
        and sum(x.numel() for x in new.parameters()) == 4737
    )
    path = tmp_path / "f.safetensors"
    path.write_bytes(raw)
    model = link.restore(path, hashlib.sha256(raw).hexdigest())
    sizes = [1, 0, 5, 301, 1]
    index = SimpleNamespace(
        sources=[SimpleNamespace(visual=range(k)) if k else None for k in sizes]
    )
    pair = np.zeros((len(sizes), 40), np.float32)
    pair[3, 2] = 1
    q = np.zeros(2048, np.float32)
    x = np.zeros((len(sizes), 2048), np.float32)
    g = link.all_scores(parent, model, index, (pair, q, x))
    assert tuple(g) == link.ARMS
    np.testing.assert_allclose(g["link"], g["erase"], atol=2e-7)
    np.testing.assert_allclose(g["plain"], g["match"], atol=2e-7)
    np.testing.assert_allclose(g["length"], g["match"] + np.log([1, 1, 5, 301, 1]))
    np.testing.assert_array_equal(g["link"][[0, 2, 4]], 0)
    assert list(article.classify(None, pair, q, x)) == list(g["bm25"])
    with pytest.raises(ValueError):
        link.restore(path, "0" * 64)


def test_mark_count_cannot_decide_zero_case():
    for valid in product((False, True), repeat=4):
        match = paper_index.rank(np.zeros(4), range(4), valid, 5)
        assert [c.location for c in match] == [k for k, x in enumerate(valid) if x]
