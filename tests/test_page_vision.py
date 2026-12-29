"""Quantization, coded representation, isolation and end-to-end gradients."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from equisymbol.document_eye import full_vision as v, observe, retina
from research.page_vision import batches as a, collect


def demo(n=17):
    torch.manual_seed(88)
    f = F.normalize(torch.randn(n, v.D))
    g = F.normalize(torch.randn(n, v.DETAIL))
    geometry = torch.randn(n, 12)
    tag = torch.randint(0, 7900, (n,))
    tag[0] = -1
    return f, g, geometry, tag


def learner(name):
    torch.manual_seed(3)
    return v.Reader(name, v.lattice()).eval()


def test_code_rows_and_pair_distances():
    from equisymbol import code

    ids = np.array([0, 1, 3, 7, 13, 17, 591, 1069, 6981, 7899])
    x = v.lattice()[ids].double()
    c = code.encode(ids)
    agreements = (c[:, None] == c[None, :]).sum(-1)
    gram = x @ x.T
    np.testing.assert_allclose(
        gram.numpy(), (13 * agreements - 8) / 96, atol=5e-8, rtol=1e-6
    )
    np.testing.assert_allclose(torch.diagonal(gram).numpy(), 1.0, atol=1e-7)
    assert agreements[np.triu_indices(10, k=1)].max() <= 3
    assert (gram @ torch.zeros(10, dtype=torch.float64)).softmax(
        -1
    ).unique().numel() == 1
    assert "bank" not in learner("code").state_dict()


def test_one_page_cannot_supply_the_boundary_of_another():
    d = a.arrange(
        [dict(seen=n, cal=cal) for n, cal in [(1, False), (130, True), (8192, False)]]
    )
    t, c = a.indices(d)
    assert c.tolist() == [1, 2] and t.tolist() == [0, *range(3, 67)]
    for order in a.plan(t):
        np.testing.assert_equal(np.sort(order), t)
    assert np.array_equal(a.plan(t), a.plan(t))


def test_storage_and_roundtrip():
    x, y, coord, target = demo(140)
    packed = a.pack(x, y, coord, target)
    restored, labels, inside = a.unpack(packed)
    assert packed.shape == (2, 128, a.BYTES)
    assert torch.equal(restored[inside], v.assemble(x, y, coord))
    assert (
        torch.equal(target, labels[inside])
        and torch.count_nonzero(labels[~inside]) == 0
    )
    assert int(inside.sum()) == 140
    before = torch.cat((x, y, coord), -1)
    assert torch.max((before - restored[inside]).abs()) <= 0.5001 / 127
    for data in (x, y, torch.zeros_like(x)):
        raw, peak = v.quantize(data)
        assert raw.dtype == torch.int8 and torch.all(raw >= -127)
        assert ((data - v.restore(raw, peak)).abs() <= 0.5001 / 127 * peak + 1e-7).all()


def test_feature_preservation():
    torch.manual_seed(9)
    fovea = retina.Fovea(v.lattice()).eval()
    gray = torch.randint(0, 256, (11, 32, 32), dtype=torch.uint8)
    low, high = v.features(fovea, gray)
    assert torch.equal(low, fovea(gray))
    torch.testing.assert_close(high.norm(dim=1), torch.ones(11))
    fovea.train()
    with pytest.raises(ValueError):
        v.features(fovea, gray)


def test_clean_pixel_extraction_and_address_inverse():
    from PIL import Image

    rng = np.random.default_rng(42)
    fovea = retina.Fovea(v.lattice()).eval()
    image = Image.fromarray(rng.integers(0, 256, (100, 144), np.uint8))
    boxes = np.array([[24, 64, 15, 16], [53.4, 26, 18, 20]], dtype=np.float32)
    attrs = observe.blank(2)
    attrs[:, 10:] = observe.descriptor(boxes, image.size, np.array([0.73, 0.98]))
    np.testing.assert_allclose(boxes, a.physical(attrs[:, 10:], image.size), atol=1e-5)
    x, g = v.acquire(fovea, image, boxes)
    attrs[:, 0] = (x @ fovea.bank.T).argmax(-1).numpy()
    sample, stats, drift = collect.page(
        fovea, image, attrs, np.array([2, -1], dtype=np.int16), "cpu"
    )
    assert stats["same"] == 2 and stats["labels"] == 1
    assert sample.shape == (1, 128, a.BYTES) and drift < 0.004


def test_hidden_and_padding_are_invisible():
    reader = learner("predict")
    x, _, valid = a.unpack(a.pack(*demo()))
    for i in (0, 2):
        hide = torch.zeros_like(valid)
        hide[:, i] = True
        z = x.clone()
        z[:, i, : a.Q] = torch.randn_like(z[:, i, : a.Q]) * 60
        z[~valid] = torch.randn_like(z[~valid]) * 100
        observed = reader.codes(x, valid, hide)
        assert torch.equal(observed[valid], reader.codes(z, valid, hide)[valid])
        z[:, i, -1] += 4.0
        assert not torch.equal(observed[valid], reader.codes(z, valid, hide)[valid])


def test_attention_changes_the_neighbor_only_when_allowed():
    x, _, valid = a.unpack(a.pack(*demo()))
    for kind in ("local", "context"):
        r = learner(kind)
        z = x.clone()
        z[:, 2, 1] = 9
        gap = r.codes(x, valid) - r.codes(z, valid)
        assert bool(gap[0, 2].abs().sum() > 0)
        assert bool(gap[0, 3].abs().sum() > 0) == (kind == "context")


@pytest.mark.parametrize("kind", v.KINDS)
def test_fit_gradient(kind):
    model = learner(kind).train()
    batch = a.unpack(a.pack(*demo()))
    missing = torch.zeros_like(batch[-1])
    missing[:, 2:4] = True
    loss, terms = a.spectral(model, batch, missing, amp=False)
    assert tuple(terms[-4:].tolist()) == (14, 2, 17, 16)
    assert torch.isfinite(loss)
    loss.backward()
    supervised = kind in ("code", "predict")
    assert bool(model.target.weight.grad.norm() > 0) == supervised
    assert model.query.weight.grad.norm() > 0 and model.bank.grad is None
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())


def test_label_ties_and_block_isolation():
    logits = torch.tensor(
        [[0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0], [7.0, 2.0, 2.0, 4.0, 3.0, 0.0, 0.0]]
    )
    scores, idx = v.first(logits)
    assert torch.equal(idx, logits.argsort(dim=-1, descending=True, stable=True)[:, :5])
    assert torch.equal(scores, logits.gather(1, idx))
    model = learner("code")
    z = v.assemble(*demo(133)[:3])
    a1 = v.read(model, z, 1.0)
    z[-1] = 0
    a2 = v.read(model, z, 1.0)
    np.testing.assert_allclose(a1[:, 5:10].sum(1), 1.0, atol=2e-7)
    np.testing.assert_equal(a1[:128], a2[:128])
    np.testing.assert_equal(a1[:-1, 10:], z[:-1, -12:].numpy())
    with pytest.raises(ValueError):
        v.read(model.train(), z, 0.5)
