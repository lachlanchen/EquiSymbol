import unittest
import numpy as np
import torch
from equisymbol.context_reader import ContextReader
from equisymbol import scan_plane as p, scan_reader as m, scan_vision as v
from radial.stream_folio import Folio


def page():
    b = np.asarray([[3, 4, 31, 24], [35, 6, 60, 21], [1, 31, 33, 51]])
    w = v.Words(
        b,
        np.array([0, 0, 1]),
        np.ones(3),
        np.asarray([[0, 5, 6, 33], [0, 13, 14, 34], [2, 2, 4, 35]]),
        np.array([0.91, 0.81, 0.6]),
    )
    return p.document(w, (61, 74))


class TestScan(unittest.TestCase):
    def test_names(self):
        tape = p.atlas()
        message = p.project(tape)
        self.assertEqual(p.terminal(message), p.NAMES)
        codes = p.directions().int()
        self.assertTrue(torch.equal(codes @ codes.T, 128 * torch.eye(96, dtype=torch.int32)))
        for r in (1, 10, 27, 31):
            field = message.clone()
            field[:, :r] *= -1
            self.assertEqual(p.terminal(field), p.NAMES)
        field = message.clone()
        field[:, :32] *= -1
        self.assertEqual(p.terminal(field), p.UNKNOWN * 95)

    def test_locations(self):
        d = page()
        self.assertEqual(d.support_view(), "AB " + p.UNKNOWN + " C")
        self.assertEqual(d.word.tolist(), [0, 0, -1, 1, -1, 2])
        self.assertEqual(d.keys.tolist(), [34, 35, 1, p.MISSING, 1, 36])
        ink = np.arange(61 * 74).reshape(61, 74).astype(np.uint8)
        quote = d.quote(ink, 0, len(d))
        self.assertEqual(quote["text"], d.support_view())
        self.assertEqual(quote["unknown"], [3])
        self.assertEqual(quote["visual"].cells[3], quote["original"].cells[3])
        for j, orig in enumerate(quote["original"].cells):
            if d.keys[j] == 1:
                continue
            x, y, w, h = d.locations[j]
            self.assertTrue(np.array_equal(orig.pixels()[:, :, 0], 255 - ink[y:h, x:w]))

    def test_reenter(self):
        q = p.picture_query("AB?")
        a = p.Table()
        first = a.query(q)
        altered = Folio(tuple(reversed(q)))
        other = a.query(p.picture_query(altered))
        np.testing.assert_array_equal(first[::-1], other)
        d = page()
        evidence, marks, loc, *_ = next(p.fields(first, d, erased=True))
        self.assertFalse(evidence[: len(q)].any())
        self.assertFalse(marks[:, 8:].any())
        self.assertFalse(loc[: len(q)].any())
        self.assertTrue(loc[len(q) :].any())

    def test_transfer(self):
        torch.manual_seed(1329)
        base = ContextReader().eval()
        table = p.Table()
        d = page()
        query = table.query(p.picture_query("AB?"))
        obs = torch.randn(97, 384)
        obs[0] = 0
        outer = list(p.fields(query, d))
        field = m.collate(outer)
        a = m.Spatial(base, "original").eval()
        new = m.Spatial(base, "spatial").eval()
        fixed = m.Spatial(base, "flat").eval()
        with torch.no_grad():
            org = a(field, obs)
            self.assertTrue(torch.equal(new(field, obs), org))
            self.assertTrue(torch.equal(fixed(field, obs), org))
            v = m.infer(a, obs, query, d)
            self.assertEqual(m.infer(new, obs, query, d), v)
            self.assertEqual(v["candidates"], 21)
        base.requires_grad_(False)
        values = new(field, obs)
        torch.logsumexp(values, dim=1).sum().backward()
        for x in (new.before, new.after):
            self.assertTrue(x.weight.grad.isfinite().all())
            self.assertGreater(float(x.weight.grad.square().sum()), 0)
        with torch.no_grad():
            new.before.weight[:, 0] = torch.rand(128)
            fixed.before.weight.copy_(new.before.weight)
            self.assertFalse(torch.equal(new(field, obs), org))
            self.assertTrue(torch.equal(fixed(field, obs), org))


if __name__ == "__main__":
    unittest.main()
