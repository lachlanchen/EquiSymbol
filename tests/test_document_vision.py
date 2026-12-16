import math
import unittest
import numpy as np
import torch
from equisymbol import scan_vision as v, scan_pixels as px, visual_features as lines
from research.document_reading import learning as l, optics as t


class TestVision(unittest.TestCase):
    def test_grid_mass(self):
        rng = torch.Generator().manual_seed(34)
        n = v.Detector()
        self.assertEqual(n.size(), 16205)
        patch = (8, 16)
        z, b = n(torch.rand((3, *patch), generator=rng))
        self.assertEqual(tuple(z.shape), (3, 2, 4))
        labels = b.detach()
        cost, terms = l.locate(z, b, torch.ones_like(z, dtype=torch.bool), labels)
        self.assertTrue(torch.isfinite(cost))
        self.assertLess(abs(float(terms[2])), 1e-6)
        loss, terms = l.locate(z, b, torch.zeros_like(z, dtype=torch.bool), torch.zeros_like(b))
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in n.parameters()))

    def test_global_labels(self):
        y, x = 38, 71
        top, left = 12, 23
        image = torch.zeros((1, px.SIDE, px.SIDE), dtype=torch.uint8)
        owners = torch.zeros((1, px.GRID, px.GRID), dtype=torch.int16)
        data = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [x - 4.0, y - 2.0, x + 5.0, y + 3.0]]])
        owners[0, y, x] = 1
        bank = l.Crops(image, owners, data)
        p, b, r = bank(torch.tensor([[0, top, left]]), torch.Generator())
        self.assertEqual(tuple(p.shape), (1, *l.PATCH))
        self.assertEqual(b.sum().item(), 1)
        self.assertEqual(r[0, :, y - top, x - left].tolist(), [4.5, 2.5, 4.5, 2.5])
        z = torch.where(b, 5.0, -10.0)
        # Second vote agrees on both endpoints.
        r[0, :, y - top, x + 1 - left] = torch.tensor([5.5, 2.5, 3.5, 2.5])
        z[0, y - top, x + 1 - left] = 4.0
        a, p = v.decode(z[0], r[0].clamp_min(0.05))
        self.assertEqual(len(p), 1)
        self.assertEqual(
            (a[0] + np.array([left, top] * 2) * px.STEP).tolist(), (data[0, 1] * px.STEP).tolist()
        )

    def test_roi_selection(self):
        b = np.array([[21, 0, 30, 8], [0, 1, 15, 10], [0, 14, 7, 26]])
        order, lines = v.reading_order(b)
        self.assertEqual(order.tolist(), [1, 0, 2])
        self.assertEqual(lines.tolist(), [0, 0, 1])
        path = np.zeros((3, px.SLOTS), dtype=np.int32)
        path[1, :7] = [0, 12, 12, 0, 12, 31, 0]
        path[2, -1] = 15
        original = v.read_runs(path)
        self.assertEqual(
            original.tolist(), [[1, 1, 3, 12], [1, 4, 5, 12], [1, 5, 6, 31], [2, 63, 64, 15]]
        )
        z = torch.nn.functional.one_hot(torch.tensor(path, dtype=torch.long), 95).float() * 8.0
        address, mass = v.identify(z.log_softmax(-1))
        np.testing.assert_array_equal(original, address)
        np.testing.assert_allclose(mass, 1.0 / (1 + 94 * math.exp(-8)), atol=2e-6)
        record = v.Words(b, lines, np.ones(3), address, mass)
        self.assertEqual(record.boundaries.tolist(), [0, 0, 3, 4])
        self.assertEqual(record.locations.shape, (4, 4))
        for j, (u, w) in enumerate(zip(record.boundaries[:-1], record.boundaries[1:])):
            if u == w:
                continue
            boxes = record.locations[u:w]
            self.assertEqual(boxes[0, 0], b[j, 0])
            self.assertEqual(boxes[-1, 2], b[j, 2])
            self.assertTrue((boxes[:, 2:] > boxes[:, :2]).all())
        np.testing.assert_array_equal(v.read_runs(np.zeros((2, px.SLOTS), int)), np.empty((0, 4), int))

    def test_blank_separation(self):
        x = torch.tensor([[[0.2, 0.8], [0.7, 0.3], [0.5, 0.5]]]).log()
        loss, _ = l.ctc(
            x, torch.tensor([[1, 1]], dtype=torch.int32), torch.tensor([3]), torch.tensor([2])
        )
        self.assertAlmostEqual(float(loss), -0.5 * math.log(0.8 * 0.7 * 0.5), 6)
        net = lines.Camera().eval()
        k = torch.nn.functional.normalize(torch.randn(94, lines.KEY), dim=-1)
        values = v.law(net, torch.rand(4, 32, px.W), k)
        self.assertLess(float(values.detach().logsumexp(-1).abs().max()), 1e-6)
        y = torch.tensor([[1] * px.CAP] * 4)
        loss, _ = l.ctc(values, y, torch.full((4,), px.SLOTS), torch.full((4,), px.CAP))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(q.grad is not None and q.grad.isfinite().all() for q in net.parameters()))

    def test_fit_data(self):
        opts = [dict(index=i, start=11 * i, labels=i + 2) for i in range(6)]
        j = l.slices(opts, 32, 1)
        seen = {i for row in opts for i in range(row["start"], row["start"] + row["labels"])}
        self.assertEqual(set(j.ravel()), seen)
        labels = torch.ones(5, 32, dtype=torch.int32)
        samples = l.Samples(torch.ones(5, 32, 128, dtype=torch.uint8), labels, None)
        band, lab, length = samples(torch.tensor([3, 2, 4]), torch.Generator().manual_seed(20))
        self.assertEqual(tuple(band.shape), (3, 32, 128))
        self.assertEqual(length.tolist(), [32] * 3)
        self.assertEqual(l.budget([0.001] * 128, 1024, "locate")["epochs"], 8)
        self.assertEqual(l.budget([1.0] * 128, 1024, "read")["epochs"], 0)
        self.assertEqual(l.budget([0.2] * 128, 1024, "read")["epochs"], 4)
        self.assertEqual(t.signed("locate", "abc")["seed"], 602990)
        with self.assertRaises(ValueError):
            t.signed("read", "abc")


if __name__ == "__main__":
    unittest.main()
