import unittest
import numpy as np
from research.document_reading import assess as s


class Panel(unittest.TestCase):
    def test_ratio(self):
        ids = ["r", "r", "x", "y", "x", "x", "x"]
        v = np.array([[0.5, 0], [0.9, 1], [0.4, 0], [0.5, 0], [0.8, 0], [0.9, 0], [0.7, 0]])
        z = s.distribution(ids, v, 520)
        groups = list(dict.fromkeys(ids))
        rng = np.random.Generator(np.random.PCG64(602990))
        for actual, picks in zip(z, rng.integers(0, 3, size=(520, 3)), strict=True):
            observed = [r for i in picks for q, r in zip(ids, v) if q == groups[i]]
            np.testing.assert_allclose(actual, np.mean(observed, 0), rtol=1e-13, atol=1e-13)

    def test_upper(self):
        self.assertEqual(s.support("cat and dog", [" Dog "])["exact"], 1)
        self.assertEqual(s.support("cat and dog", [" Dog "])["literal"], 0)
        self.assertEqual(s.measures("DOG ", ["dog"]), dict(anls=1.0, exact=1, literal=0))
        self.assertEqual(s.support("cat and dog", ["!", "gdog"])["anls"], 0.75)
        self.assertEqual(s.measures("cat", ["cuts"])["anls"], 0.0)
        self.assertEqual(s.measures("", [""])["exact"], 0)

    def test_gate(self):
        positive = dict(anls=1.0, exact=1, literal=0)
        zero = dict(anls=0.0, exact=0, literal=0)
        data = [
            dict(
                document=i,
                page=i,
                scores={k: positive if k in ("spatial", "reachable") else zero for k in s.PRIMARY},
                timed={
                    k: positive if k in ("image", "image_stopped", "fresh") else zero for k in s.CONTROL
                },
            )
            for i in range(5)
        ]
        p = s.panel(data, reps=100)
        t = s.panel(data, s.CONTROL, s.CONTROL_PAIRS, "timed", 100)
        self.assertEqual(p["methods"]["spatial"]["counts"]["exact"], 5)
        d = dict(parameter_ratio=100.0, speed_ratio=1.0, same_board=True)
        result = s.decision(p, p, t, d, dict(no_drop=True))
        self.assertTrue(result["hundredfold_parameters"])
        self.assertFalse(result["hundredfold_speed"])
        self.assertFalse(s.decision(p, None, t, d, dict(no_drop=True))["useful"])
        self.assertFalse(s.decision(p, p, t, d, dict(no_drop=False))["useful"])
