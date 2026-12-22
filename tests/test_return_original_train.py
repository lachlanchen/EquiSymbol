import numpy as np
import torch
from research.return_original import fit as trainer, material
from research.glyph_reentry import study as eye


def test_multiplets():
    torch.manual_seed(13)
    torch.set_num_threads(1)
    q = torch.randn(6, 4) * 0.1
    p = torch.randn(6, 4) * 0.1
    labels = torch.tensor([1, 1, 2, 2, 2, 3])
    q.requires_grad_(True)
    loss, obs = trainer.objective(q, p, labels)
    sims = (q.detach().double() @ p.double().T).numpy()
    z = 16 * (sims - 0.5)
    ce = []
    pos = []
    neg = []
    for r in (z, z.T):
        for i, x in enumerate(r):
            y = (labels == labels[i]).numpy()
            ce.append(np.log(np.sum(np.exp(x))) - x[y].mean())
            pos.extend(np.log1p(np.exp(-x[y])))
            neg.extend(np.log1p(np.exp(x[~y])))
    assert abs(loss.item() - np.mean(ce) - 0.25 * (np.mean(pos) + np.mean(neg))) < 1e-6
    assert loss.item() == trainer.objective(p, q, labels)[0].item()
    assert obs[0].abs() < 1
    loss.backward()
    assert q.grad.isfinite().all() and q.grad.norm() > 0


def test_resampling():
    order = trainer.order(material.N, 256)
    assert order.shape == (1824, 256, 2)
    assert np.array_equal(order, trainer.order(material.N, 256))
    for run in order.reshape(24, -1, 2):
        assert np.array_equal(np.sort(run[: material.N, 0]), np.arange(material.N))
        assert np.unique(run[material.N :, 0]).size == len(run) - material.N
        assert np.array_equal(np.unique(run[:, 1]), np.arange(4))


def test_rectangle():
    rng = np.random.default_rng(5)
    for a, b in ((-10, 1.25), (100.2, 1000), (0, 230)):
        case = dict(rectangle=[a, 1, b, 1, b, 78, a, 78], size=[230, 64])
        box = material.rectangles(case, rng)
        assert box.shape == (4, 4)
        assert box[0].tolist() == [max(0, int(a)), 1, min(230, int(np.ceil(b))), 64]
        assert np.all(box[:, :2] < box[:, 2:])
        assert np.all(box[:, 2:] <= [230, 64])


def test_restore_parent():
    torch.set_num_threads(1)
    net = trainer.m.load(sha=trainer.origin(), path=eye.weight("matcher"), parent=True)
    assert not any(p.requires_grad for p in net.parameters())
    assert not hasattr(net, "study")
    u = torch.randint(0, 256, size=(4, 1, 32, 128), dtype=torch.uint8)
    v = net.requires_grad_(True).train()(u)
    loss, _ = trainer.objective(*v.chunk(2), torch.arange(2))
    loss.backward()
    assert all(p.grad.isfinite().all() for p in net.parameters())
