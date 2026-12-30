import unittest
import numpy as np
from . import grade as g


def case(i, scores, clean=True):
    return dict(
        document=i,
        windows=i,
        clean=clean,
        scores={
            k: dict(anls=v, literal=int(v == 1), exact=int(v == 1))
            for k, v in zip(g.NAMES, scores, strict=True)
        },
    )


class Decision(unittest.TestCase):
    def test_clusters(self):
        rows = [
            case(1, [1, 0, 0, 0, 0]),
            case(1, [1, 0, 0, 0, 0]),
            case(2, [0, 1, 0, 0, 1]),
        ]
        res = g.compare(rows, 1200)
        self.assertEqual(res["documents"], 2)
        self.assertEqual(res["n"], 3)
        measure = res["measures"]["over_page"]
        self.assertAlmostEqual(measure["mean"], 1 / 3)
        self.assertEqual(measure["interval"], [-1, 1])
        self.assertEqual(res["exact"]["difference"]["literal"], 2)

    def test_each_requirement_needed(self):
        good = case(1, [1, 0.21, 0.12, 0.06, 0.05])
        self.assertTrue(g.assess([good], 100)["eligible"])
        for i in range(1, 5):
            values = [1, 0.21, 0.12, 0.06, 0.05]
            values[i] = 1
            res = g.assess([case(1, values)], 100)
            self.assertFalse(res["eligible"])
            self.assertEqual(sum(res["gates"].values()), 4)
        bad = case(1, [0.42, 0.21, 0.12, 0.06, 1], False)
        result = g.assess([good] + [bad] * 3, 100)
        self.assertFalse(result["eligible"])
        self.assertEqual(sum(result["gates"].values()), 4)
        self.assertIsNone(result["groups"]["multiple"])
        self.assertFalse(result["gates"]["overall"])

    def test_paired_resampling(self):
        rng = np.random.default_rng(11245)
        rows = [
            case(i, rng.uniform(0, 1, len(g.NAMES)).tolist())
            for i in range(8)
            for _ in range(1 + i % 4)
        ]
        n = 1024
        res = g.assess(rows, n)["groups"]["all"]["measures"]
        sample = np.random.Generator(np.random.PCG64(g.SEED)).integers(0, 8, (n, 8))
        for k in g.NAMES[1:]:
            obs = [
                [
                    r["scores"]["difference"]["anls"] - r["scores"][k]["anls"]
                    for r in rows
                    if r["document"] == i
                ]
                for i in range(8)
            ]
            est = [np.mean([v for z in a for v in obs[z]]) for a in sample]
            np.testing.assert_allclose(
                res["over_" + k]["interval"],
                np.percentile(est, [2.5, 97.5]),
                atol=1e-14,
                rtol=0.0,
            )
