from hashlib import sha256
import unittest
from types import SimpleNamespace

from research.document_reading import enroll as e


class Reserve(unittest.TestCase):
    def setUp(self):
        self.pages = {
            k: dict(document=d, pixels=p, encoded=k, shape=[30, 20], page=k)
            for k, d, p in [(1, "a", 1), (2, "a", 4), (3, "b", 1), (4, "c", 6), (5, "d", 8)]
        }
        self.rows = [
            dict(index=i, id=i + 40, document=self.pages[k]["document"], page=k, question=str(i))
            for i, k in enumerate([2, 1, 1, 3, 4, 5, 4])
        ]

    def test_recipient(self):
        self.assertEqual(e.donors(self.pages), {1: 4, 2: 3, 3: 4, 4: 5, 5: 1})
        with self.assertRaises(ValueError):
            e.donors({1: self.pages[1], 3: self.pages[3]})

    def test_choose(self):
        chosen = e.subset(self.rows, cap=3)
        order = sorted("abcd", key=lambda x: sha256(b"document/602990/" + x.encode()).digest())
        self.assertEqual([self.rows[k]["document"] for k in chosen], order[:3])

        def key(k):
            return sha256(b"single/602990/" + str(40 + k).encode()).hexdigest()

        for i in chosen:
            self.assertTrue(
                all(
                    key(i) <= key(j)
                    for j, r in enumerate(self.rows)
                    if r["document"] == self.rows[i]["document"]
                )
            )

    def test_sensitivity(self):
        def f(s):
            return [SimpleNamespace(width=1, height=1, rgba=b"abcd")]

        rows = e.arrange(
            self.rows,
            self.pages,
            [dict(document="c", page=26, pixels=4, encoded=98)],
            {40: e.tag("4")},
            cap=3,
            renderer=f,
        )
        self.assertEqual([r["clean"] for r in rows], [False, False, False, True, False, True, False])
        counts = e.summary(rows)
        self.assertEqual(counts["exposure"]["wording"], 1)
        self.assertEqual(counts["exposure"]["identifier"], 1)
        self.assertEqual(counts["disjoint"]["questions"], 2)
        self.assertEqual((counts["all"]["sources"], counts["timed"]["sources"]), (4, 3))

    def test_no_answers(self):
        self.assertFalse({"answers", "question_types"}.intersection(e.PICTURE))
        self.assertEqual(len(e.PICTURE), 7)
