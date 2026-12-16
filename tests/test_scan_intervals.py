import unittest
import numpy as np
import torch
from equisymbol import scan_intervals as s


def local(plan, k):
    start, end = list(plan)[k]
    score = np.full((s.CELLS, s.INTERVAL), -np.inf)
    n = end - start
    score[plan.question : plan.question + n] = np.where(
        np.arange(n)[:, None] + np.arange(s.INTERVAL) < n, 0, -np.inf
    )
    return score


class Windows(unittest.TestCase):
    def test_cover(self):
        for q, n in ((18, 2), (39, 932), (139, 1153), (220, 10885), (816, 420)):
            p = s.Windows(q, n)
            coords = np.zeros((n, 96), int)
            for start, end in p:
                self.assertEqual(start % 4, 0)
                idx = np.arange(end - start)[:, None] + np.arange(96)
                coords[start:end] += idx < end - start
            i, j = np.nonzero(np.arange(n)[:, None] + np.arange(96) < n)
            self.assertTrue((coords[i, j] > 0).all())
            np.testing.assert_array_equal(coords[i, j], p.coverage(i, i + j + 1))
        with self.assertRaises(ValueError):
            s.Windows(862, 1)

    def test_no_boundary_bias(self):
        p = s.Windows(34, 1482)
        z = [local(p, k) for k in range(p.count)]
        r = s.select(p, z)
        self.assertEqual(r["start"], 0)
        self.assertAlmostEqual(r["probability"], 1 / r["candidates"], places=10)
        begin = p.step + 4
        for i, (u, _) in enumerate(p):
            z[i][p.question + begin - u, :2] = np.log([9 if not i else 1, 8])
        best = s.select(p, z)
        self.assertEqual((best["start"], best["end"], best["views"]), (begin, begin + 2, 2))
        self.assertAlmostEqual(np.exp(best["score"]), 8, places=5)

    def test_full_mass_and_gradient(self):
        rng = np.random.default_rng(342)
        A, B = s.Windows(148, 2437), s.Windows(43, 16)
        windows = [(j, p, i, u, w) for j, p in enumerate((A, B)) for i, (u, w) in enumerate(p)]
        x = []
        y = []
        for j, p, i, start, end in windows:
            z = local(p, i)
            z += rng.normal(size=z.shape)
            x.append(z)
            target = p.step + 2 if j == 0 else 4
            y.append((p.question + target - start) * 96 if start <= target < end else -1)
        x = torch.tensor(np.stack(x), dtype=torch.float32).flatten(1).requires_grad_()
        y = torch.tensor(y)[:, None]
        sizes = torch.tensor([[p.question, w - u] for j, p, i, u, w in windows])
        src = torch.tensor([u for j, p, i, u, w in windows])
        n = torch.tensor([p.count for _, p, *_ in windows])
        factor = s.correction(sizes, src, n, s.CELLS)
        owner = torch.tensor([j for j, *_ in windows])
        computed = s.marginal(x, factor, owner, 2, y, torch.zeros_like(y)).sum()
        manual = []
        for j, p in enumerate((A, B)):
            # Independently pool in the ordinary probability domain.
            z = torch.zeros((p.length, 96), dtype=torch.float64)
            count = torch.zeros_like(z)
            for row, (k, _, i, start, end) in enumerate(windows):
                if k != j:
                    continue
                part = x[row].reshape(-1, 96)[p.question : p.question + end - start].double().exp()
                z[start:end] += part
                count[start:end] += part.detach() > 0
            pooled = z / count.clamp_min(1)
            target = p.step + 2 if j == 0 else 4
            manual.append((pooled.sum() / pooled[target, 0]).log())
        naive = sum(manual)
        self.assertAlmostEqual(float(naive.detach()), float(computed.detach()), places=5)
        auto = torch.autograd.grad(computed, x)[0]
        ref = torch.autograd.grad(naive, x)[0]
        self.assertTrue(torch.isfinite(auto).all())
        self.assertLess(float((auto - ref).abs().max()), 2e-6)


if __name__ == "__main__":
    unittest.main()
