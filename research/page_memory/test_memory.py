import unittest
import numpy as np
import torch
from torch.nn import functional as F

from equisymbol import page_memory as m, scan_intervals as cover
from equisymbol.phrase_reader import Field
from equisymbol.evidence_reader import EvidenceReader


def direct(w, v, mass, owner, groups):
    out = []
    for j in range(groups):
        pick = owner == j
        weight = w[pick].flatten(0, 1)
        positive = mass[pick].reshape(-1)
        x = weight + positive.log().unsqueeze(-1)
        out.append(F.softmax(x, dim=0).T @ v[pick].flatten(0, 1))
    return torch.stack(out)


class MemoryTests(unittest.TestCase):
    def test_crossing(self):
        torch.manual_seed(8)
        w, v = (torch.randn(5, 8, d, dtype=torch.float64, requires_grad=True) for d in (7, 12))
        ins = torch.rand(5, 8, dtype=torch.float64)
        ins[:, :2] = 0
        with torch.no_grad():
            w[:, 1] = 1e9
            w[0, 2, 0] = 4000
        ids = torch.tensor([1, 0, 0, 1, 0])
        ours = m.summarize(w, v, ins, ids, 2)
        ref = direct(w, v, ins, ids, 2)
        torch.testing.assert_close(ref, ours, rtol=1e-12, atol=2e-13)
        a, b = torch.autograd.grad(ours[ids[0]].square().sum(), (w, v))
        r, s = torch.autograd.grad(ref[ids[0]].square().sum(), (w, v))
        for x, y in zip((a, b), (r, s)):
            torch.testing.assert_close(x, y, rtol=1e-12, atol=2e-13)
            self.assertEqual(int(x[ids == 0].count_nonzero()), 0)
            self.assertEqual(int(x[:, :2].count_nonzero()), 0)
            self.assertGreater(float(x[3].abs().sum()), 0.0)

    def test_partition_of_unity(self):
        for q, n in [(17, 400), (32, 2271), (856, 220)]:
            plan = cover.Windows(q, n)
            ij = torch.tensor(list(plan))
            size = torch.stack((ij.new_full((len(ij),), q), ij[:, 1] - ij[:, 0]), 1)
            adjust = cover.correction(size, ij[:, 0], ij.new_full((len(ij),), len(ij)), 960)
            shares = m.base_weight(size, 960, adjust)
            total = np.zeros(n)
            for i, (start, end) in enumerate(plan):
                self.assertTrue((shares[i, :q] == 0).all())
                self.assertTrue((shares[i, q + end - start :] == 0).all())
                total[start:end] += shares[i, q : q + end - start].numpy()
            np.testing.assert_allclose(total, np.ones(n), rtol=1e-6)

    def test_duplicate_votes(self):
        # Alternate partition into phrases, constant keys on both halves.
        w = torch.tensor([[[0.7, 1.0], [-0.5, 2.0]]])
        v = torch.tensor([[[2.0, 1.0], [1.0, 2.0]]])
        goal = m.summarize(w, v, torch.tensor([[1.0, 3.0]]), torch.tensor([0]), 1)
        got = m.summarize(
            w.expand(2, -1, -1),
            v.expand(2, -1, -1),
            torch.tensor([[0.5, 2.0], [0.5, 1.0]]),
            torch.zeros(2, dtype=torch.long),
            1,
        )
        torch.testing.assert_close(goal, got)

    def test_actual_layers(self):
        torch.manual_seed(19)
        base = EvidenceReader(50).requires_grad_(False).eval()
        # The untrained backbone starts with a closed optical projection.
        # A fitted backbone has learned an update to this matrix.
        with torch.no_grad():
            torch.nn.init.xavier_uniform_(base.fuse.weight)
        net = m.PageReader(base, "page")
        self.assertTrue(net.base is base)
        self.assertFalse(net.train().base.training)
        self.assertLess(
            16970204 + 13449 + 671813 + 16205 + sum(p.numel() for p in net.added().values()), 21275320
        )
        words = torch.tensor([[0, 5, 2, 2, 7, 9, 10, 2, 1]] * 3)
        marks = torch.tensor([[1, 4, 5, 5, 6]] * 3)
        f = Field(words, marks, torch.randn(3, 5, 384), torch.rand(3, 5, 18), torch.tensor([[1, 4]] * 3))
        arg = m.Scan(
            f,
            torch.randn(3, 5, 5),
            torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]] * 3),
            torch.tensor([0, 1, 0]),
            2,
        )
        net.eval()
        torch.testing.assert_close(base(f), net(arg), atol=1e-6, rtol=1e-6)
        loss = -net.train()(arg).log_softmax(-1)[:, 96].sum()
        self.assertTrue(loss.isfinite())
        loss.backward()
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        self.assertTrue(
            all(p.grad is not None and p.grad.isfinite().all() for p in net.added().values())
        )
        other = m.PageReader(base, "local")
        with torch.no_grad():
            for p in net.added().values():
                p.add_(torch.randn_like(p) * 0.02)
        other.restore(net.added())
        with self.assertRaises(ValueError):
            other.restore(dict(net.added(), junk=None))
        net.eval()
        a, b = net(arg), other(arg)
        self.assertTrue(torch.equal(a[1], b[1]))
        self.assertFalse(torch.equal(a[[0, 2]], b[[0, 2]]))
        f.optics[0] *= 100
        self.assertTrue(torch.equal(other(arg)[2], b[2]))
        self.assertFalse(torch.equal(net(arg)[2], a[2]))
        self.assertTrue(torch.equal(net(arg)[1], a[1]))
