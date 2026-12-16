import unittest
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from equisymbol import scan_reader as model
from research.document_reading import supervision as s, course as c


def training(directory):
    cases = [["all", "the", "word", "word"], ["C"] * 600 + ["D"] * 110, ["Cats", "are", "here"]]
    targets = [["word", "other"], ["C C D"], ["HERO"]]
    with ExitStack() as stack:
        io = {k: stack.enter_context((directory / k).open("xb")) for k in s.FILES[:-1]}
        data = s.Data(io)
        for j, line in enumerate(cases):
            x = np.arange(len(line)) * 16
            rects = np.stack([x, x * 0 + 1, x + 12, x * 0 + 10], 1).astype(int)
            view = s.supplied(dict(rectangles=rects, words=line, size=(20, int(x[-1]) + 16)))
            data.add(
                dict(page=j, index=j, fold="training"),
                view,
                view,
                [
                    dict(
                        questionId=j,
                        question="Where was the word?",
                        data_split="train",
                        docId=j,
                        answers=targets[j],
                    )
                ],
            )
        if data.total != 6:
            raise AssertionError()
        np.save(directory / "ink.npy", np.random.default_rng(33).normal(size=(105, 384)).astype("f"))
    s.check_arrays(data.cursor, data.total, folder=directory)
    return data


class Course(unittest.TestCase):
    def test_coverage(self):
        with TemporaryDirectory() as d, patch.object(s, "DIR", Path(d)):
            cohort = training(Path(d))
            self.assertEqual(cohort.total, 6)
            self.assertEqual(cohort.counts["observed"]["exact"], 2)
            plan = c.Course("cpu")
            self.assertEqual(c.digest(c.tasks(plan, 2)), c.digest(c.tasks(plan, 2)))
            self.assertEqual(c.budget([0.4] * 128, plan)["traversals"], 6)
            self.assertEqual(c.budget([1600] * 128, plan)["traversals"], 0)
            for step in plan.orders[0]:
                batch = plan.batch(step)
                self.assertEqual(len(batch.field.xy), step.windows)
                self.assertTrue(batch.offsets.isfinite().all())
                self.assertEqual(batch.cases, len(step.views))
                if step.width == 960:
                    self.assertEqual(batch.field.sizes.shape[0], 4)
                    self.assertTrue((batch.sites < 0).any())
                    self.assertGreater(float(batch.offsets.max()), 0.6)
                else:
                    self.assertGreater(float(batch.sites.max()), 0.0)
                    self.assertEqual(float(batch.offsets.max()), 0.0)

    def test_one_full_update(self):
        with TemporaryDirectory() as d, patch.object(s, "DIR", Path(d)):
            training(Path(d))
            data = c.Course("cpu")
            origin = model.ContextReader().requires_grad_(False).eval()
            frozen = c.broad.backbone(origin)
            net = model.Spatial(origin, "spatial")
            opt = c.setup(net)
            step = min(data.orders[0], key=lambda t: t.width)
            measured, count = c.update(net, opt, step, data, None, data.bank, 1, 3)
            self.assertGreater(count, 0)
            self.assertTrue(measured.isfinite().all())
            self.assertTrue(net.before.weight.count_nonzero())
            self.assertTrue(net.after.weight.count_nonzero())
            self.assertEqual(frozen, c.broad.backbone(origin))

    def test_unnamed(self):
        self.assertEqual(s.labels([96, 2 * 96 + 7, 9 * 96 + 3], 1, 10, 7).tolist(), [7 * 96, 8 * 96 + 7])
        rec = s.supplied(dict(rectangles=np.empty((0, 4), int), words=[], size=(4, 4)))
        self.assertEqual(rec.support_view(), "")
        self.assertEqual(s.credit.addresses(rec.support_view(), ["abc"]), (0, []))


if __name__ == "__main__":
    unittest.main()
