import math
import itertools
import unittest
from fractions import Fraction
from random import Random
from research.document_reading.credit import UNKNOWN, addresses, utility


def full(page, refs, width):
    best = Fraction(0)
    pairs = []
    for i in range(len(page)):
        if page[i] == " ":
            continue
        for j in range(i, min(i + width, len(page))):
            if page[j] == " ":
                continue
            rank = utility(page[i : j + 1], refs)
            if rank and rank >= best:
                if rank > best:
                    pairs.clear()
                pairs.append(width * i + (j - i))
                best = rank
    return best, pairs


class TestCredit(unittest.TestCase):
    def test_short(self):
        for length in range(1, 7):
            for data in itertools.product("ab", repeat=length):
                page = "".join(data)
                for roles in (["a"], ["abb", "BA"], ["abbb", "bba", "bbbbb", "ababa"]):
                    self.assertEqual(full(page, roles, 4), addresses(page, roles, 4))
        self.assertEqual(addresses("BA ab", ["BC", "db"]), (Fraction(0), []))
        self.assertEqual(addresses("A a", ["a"]), (1, [0, 2 * 96]))
        self.assertEqual(addresses("a" * 328, ["A"])[1], list(range(0, 328 * 96, 96)))

    def test_mixed(self):
        rng = Random(7081)
        for _ in range(80):
            page = " ".join(
                "".join(rng.choices("Aabc" + UNKNOWN, k=rng.randint(1, 8))) for _ in range(5)
            )
            labels = [
                "".join(rng.choices("cdaabC \t中" + UNKNOWN, k=rng.randint(1, 20))) for _ in range(3)
            ]
            self.assertEqual(full(page, labels, 16), addresses(page, labels, 16))
        with self.assertRaises(ValueError):
            addresses("a  b", ["ab"])
        with self.assertRaises(ValueError):
            addresses("ä", ["ä"])

    def test_boundaries(self):
        rng = Random(71251)
        x = "".join(rng.choices("abcb", k=212))
        for size in (1, 62, 63, 64, 65, 66, 95, 96, 97, 127, 128, 129, 137, 150, 190, 191, 192):
            s = x[:size]
            page = "x" + x[:102] + "yz"
            self.assertEqual(full(page, [s], 96), addresses(page, [s]))
        self.assertEqual(utility("  B c   D ", ["a", "b  c D"]), 1)
        self.assertFalse(utility("", [""]))
        self.assertTrue(math.isclose(float(utility("abD", ["AbE"])), 2 / 3))


if __name__ == "__main__":
    unittest.main()
