from research.emit_stream_recurrence import donors, ARMS
from research.grade_stream_recurrence import paired
from research.stream_bronze import projection


def test_match_control():
    a = (1,) * 12
    b = (2,) * 12
    c = (3,) * 12
    d = (4,) * 12
    w = [[a, b, c], [b], [a, d], [c, b]]
    q = [dict(cases=x) for x in w]
    assert donors(0, q, w) == ([a, d, c], [[2, 1], [3, 0]])
    assert donors(2, q, w) == ([a, c], [[3, 0]])
    assert donors(3, q, w) == ([c, a], [[0, 0]])
    assert donors(1, q, w) == ([b], [])
    assert projection("文[UNK-25304-1]□") == "文\ufffc□"


def test_exact_interval():
    c = paired([dict(arms={a: dict(one=int(a == "pooled")) for a in ARMS})] * 9)
    assert c["first"] == dict(gain=1.0, improved=9, lost=0, interval=[1.0, 1.0])
    assert c["neural"] == c["first"]
