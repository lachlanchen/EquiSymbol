import json
import unittest
import numpy as np
from research.document_reading import align as a


class TestAlignment(unittest.TestCase):
    def test_repeated(self):
        # Two candidates duplicate the same location. Scoring must use the higher-confidence one.
        x = a.restore(
            dict(
                boxes=[[0, 0, 9, 8], [0, 0, 10, 8], [20, 0, 28, 8]],
                lines=[0, 0, 0],
                scores=[0.85, 0.82, 0.97],
                probabilities=[0.83, 0.81, 0.99],
                runs=[[0, 5, 7, 33], [1, 5, 7, 34], [2, 8, 10, 35]],
            )
        )
        ref = dict(
            rectangles=np.asarray([[0, 0, 10, 8], [10, 0, 17, 8], [20, 0, 28, 8]]), words=["A", "A", "c"]
        )
        save = json.loads(a.line(a.arrays(x)))
        y = a.restore(save)
        np.testing.assert_array_equal(y.locations, x.locations)
        self.assertEqual(a.strings(y), ["A", "B", "C"])
        c = a.page_counts(y, ref)
        self.assertEqual((c["located"], c["exact"], c["folded"], c["edits"]), (2, 1, 2, 3))
        self.assertAlmostEqual(a.summary(c)["exact_scores"]["f1"], 1 / 3)

    def test_empty(self):
        pred = a.restore({k: [] for k in a.FIELDS})
        ref = dict(rectangles=np.asarray([[0, 0, 12, 8]]), words=["No"])
        c = a.page_counts(pred, ref)
        self.assertEqual(c["edits"], 2)
        self.assertEqual(a.summary(c)["located_scores"]["f1"], 0)
        self.assertEqual(a.strings(pred), [])
        self.assertEqual(pred.locations.shape, (0, 4))

    def test_reference_spacing(self):
        claim = a.exists("Ab 12X", [{"answers": ["ab 12"]}, {"answers": ["b1"]}, {"answers": ["X"]}])
        self.assertEqual((claim["verbatim"], claim["lowercase"], claim["joined"]), (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
