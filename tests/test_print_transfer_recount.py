import numpy as np
from research.print_transfer.recount import grade, summarize


def answer(text, stop="stop", valid=True):
    return dict(text=text, stop=stop, valid=valid)


def test_answer_location():
    assert grade(answer("1\n−１，０３１.0"), "-1031") == (True, True)
    assert grade(answer("answer is 12.0."), "12") == (False, True)
    assert grade(answer("answer is 1,234\n1.23"), "1234") == (False, False)
    assert grade(answer("1,23"), "123") == (False, False)
    assert grade(answer("12", stop="cap"), "12") == (False, False)
    assert grade(answer("12", valid=False), "12") == (False, False)
    assert grade(answer("A!"), "A", True) == (False, True)
    assert grade(answer("Ask A"), "A", True) == (False, False)
    assert grade(answer("A：..."), "A", True) == (False, True)
    assert grade(answer(" B\n", "close"), "B", True) == (True, True)


def test_changing_the_answer_on_just_one_print_and_reversing_the_effect():
    # Four questions, four failures of just one rendition.
    h = np.ones((4, 2, 2, 2), bool)
    h[0, 0, 0, 1] = False
    h[0, 1, 1, 0] = False
    h[1, 0, 1, 1] = False
    h[2, 1, 1, 1] = False
    s = summarize(h)
    assert s["joint"] == [[0, 1, 0], [1, 1, 0], [1, 0, 0]]
    assert s["change"] == -0.5
    assert s["batched"]["delta"] == 0
    assert s["single"]["ci"] == [-1, 0]
    assert s["single"]["lost"] == 2
    assert s["single"]["choice"] == 2
    assert s["single"]["photo"] == 4
