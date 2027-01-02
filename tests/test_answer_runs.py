"""Using published inventory order only as a tie rule, compare with all intervals."""

from itertools import product
import pytest
from equisymbol.answer_runs.law import Page


def test_whole_run_language_and_all_its_spellings():
    paths = tuple(w for n in range(4) for w in product([2, 3], repeat=n) if w != (3, 3))
    ids = {k: i for i, k in enumerate(paths)}
    checked = 0

    def visit(reader, prefix, choices):
        nonlocal checked
        options = reader.options().tolist()
        q = reader.document.page

        def find(words):
            return [
                (i, i + len(words))
                for i in range(len(q))
                if q[i : i + len(words)] == words
            ]

        assert reader.intervals() == (find(prefix) if prefix else [])
        assert options == [0] + [
            i for i, v in enumerate(paths) if v and find(prefix + v)
        ]
        checked += 1
        for i in options[1:]:
            child = reader.document.cursor()
            for k in (*choices, i):
                child.advance(k)
            visit(child, prefix + paths[i], choices + [i])
        reader.advance(0)
        with pytest.raises(ValueError):
            reader.options()

    for n in range(1, 6):
        for q in product((2, 3), repeat=n):
            visit(Page(paths, ids, q).cursor(), (), [])
    assert checked > 1200


def test_cannot_join_two_unrelated_spans():
    paths = ((), (2,), (3,), (4,), (5,), (2, 3), (3, 4))
    d = Page(paths, {k: i for i, k in enumerate(paths)}, (2, 3, 2, 3, 4, 5))
    candidate = d.cursor()
    candidate.advance(5)
    assert candidate.intervals() == [
        (0, 2),
        (2, 4),
    ] and candidate.options().tolist() == [0, 1, 3, 5]
    with pytest.raises(ValueError):
        candidate.advance(4)
    candidate.advance(3)
    assert candidate.intervals() == [(2, 5)]
    other = d.cursor()
    other.advance(1)
    other.advance(6)
    assert candidate.intervals() == other.intervals()
    assert other.options().tolist() == [0, 4]
