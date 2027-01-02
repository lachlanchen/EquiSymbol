import pytest
import numpy as np
from research.open_quote import course
from equisymbol.open_quote.pages import Book, Pattern, CAP


class Alphabet:
    count = 5
    width = 8
    indices = {(i,): i - 1 for i in range(2, 6)}
    paths = ((), (2,), (3,), (4,), (5,))
    seeds = tuple((i,) for i in range(8))
    suffix = (7,)
    prefix = (5,)


class Fixture:
    prefix = Alphabet.prefix
    boundary = (6,)
    abc = Alphabet()

    class ink:
        names = ["", "", "a", "b", "c", " "]
        destination = {" ": 5}

    def compress(self, x):
        return tuple(k - 1 for k in x)


def original():
    doc = dict(
        positive=True,
        calibration=False,
        index_address=1,
        index=0,
        domain="cmrc",
        group="a",
        uid="a1",
        source=course.c.digest("ab a"),
        question=course.c.digest("c"),
        target=course.c.digest("ab"),
    )
    return (
        np.array([[1, 0, 8, 3, 2, 0]]),
        np.array([5, 1, 2, 4, 1, 6, 3, 7, 1, 2, 0]),
        doc,
    )


def test_unpack_agreement():
    ix, data, doc = original()
    assert course.unpack(Fixture(), ix[0], data, doc) == ((2, 3, 5, 2), (4,), (2, 3))
    for k in ("source", "question", "target"):
        assert course.unpack(Fixture(), ix[0], data, dict(doc, **{k: "0" * 64})) is None
    with pytest.raises(AssertionError):
        course.unpack(Fixture(), ix[0], data, dict(doc, calibration=True))


def test_course_rebuild():
    ix, data, doc = original()
    t = Fixture()
    book = Book(t)
    rows, runs, records, counts = course.compile_data(t, ix, data, [doc])
    info = records[0]
    assert counts["lessons"] == 1 and rows[0, 5] == info["active"]
    assert 5 not in info["hidden"]
    expected = Pattern.allocate((2, 3, 5, 2), (4,), book.first, info["hidden"])
    raw = tuple(runs[: rows[0, 2]])
    assert book.line(expected.page, expected.question) == raw
    assert runs[0] == 5 + CAP and runs[-2] == expected.page[1] - 1 and runs[-1] == 0
    noentry = dict(doc, index_address=1024, uid="b1", index=1, calibration=True)
    both = np.concatenate([ix, np.array([[1024, 11, 8, 3, 2, 0]])])
    selected = course.compile_data(
        t, both, np.concatenate([data, data]), [doc, noentry]
    )
    assert np.array_equal(runs, selected[1])
    assert selected[2:] == (records, counts)


def test_priority_and_refusal():
    book = Book(Fixture())
    p, q = (2, 3, 5, 2), (4,)
    seen = set()
    for k in range(1, 41):
        choices, priority, budget = course.choose(p, q, (2,), 5, k)
        assert priority is False or 2 in choices
        assert budget <= CAP
        seen.add(priority)
        mode, (line, reply, info) = course.lesson(book, (p, q, ()), k)
        assert mode == "kept" and line and reply == (0,) and info["reply"] == 0
    assert seen == {False, True}
