from itertools import product
import math
from equisymbol import list_reader
from research.reading_lists import grade, check, emit
from research.answer_sets import grade as prior


def test_reachable():
    clauses = [
        "  A ...ß? 你好 ,! İ",
        " 🙂",
        " x" + " " * 95 + "y",
        " x" + " " * 94 + "y",
        " .",
        "A",
        ".. A!",
    ]
    for passage in clauses:
        gold = [
            ["x", "y", "xy", "", "i", "s", "SS", "A", "你好", "?", "!"],
            ["🙂", "A...", "好", "a ...ß?你"],
        ]
        terms = [set(map(check.canonical, a)) for a in gold]
        observed = grade.reachable(passage, gold)
        wanted = {
            check.canonical(passage[i : i + d])
            for i in range(len(passage))
            for d in range(1, 97)
        }
        assert observed == set.union(*terms).intersection(wanted)
        assert check.bound(passage, terms)[0] == grade.ceiling(passage, gold)["f1"]


def test_grades():
    for values in list(product(["a", None, "!", " X "], repeat=2)) + [[], None]:
        refs = [[], ["x"], ["a", "b"], ["!", "a", "x"]]
        labels = [set(map(check.canonical, x)) for x in refs]
        u = prior.score(values, refs)
        assert check.assess(values, labels) == (u["f1"], u["exact"])
        assert math.isfinite(u["f1"])
    assert issubclass(list_reader.Reader, emit.original.product.Reader)
