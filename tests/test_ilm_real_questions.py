"""Title format never consults answers, a lookup collection or model scores."""

from research.line_binding.panel import candidate, ranked
from research.line_binding.questions import address, subset, SEARCH


def test_english():
    for t in ['What is the origin of "red letter" in print?', "What does “far-off” mean?"]:
        k, i, j = candidate("english", t)
        assert k == "english" and t[i:j] in {"red letter", "far-off"}
    for t in [
        'What do "brake" and "break" mean?',
        'What does "ab” mean?',
        'How is "wood" related to Wood?',
        'What is the word "3-D"?',
    ]:
        assert isinstance(candidate("english", t), str)


def test_han():
    for t in ["When is 姐 used?", "What did 未来 mean in the past?"]:
        k, i, j = candidate("chinese", t)
        assert k == ("han" if j - i == 1 else "compound")
        assert t[i:j] in {"姐", "未来"}
    for t in [
        "Where did 姐 and 妹 originate?",
        "When is 姐  used?",
        "A 未来 BCD plus\n",
        "Which is 𤭢 or 口?",
        "Use 未来",
    ]:
        assert isinstance(candidate("chinese", t), str)


def test_first_rank_and_exposure():
    def case(k, t):
        return dict(record={"group": "english", "rank": k}, text=t, left=0, right=len(t))

    a, b, c, d = case("01", "red"), case("00", "RED"), case("20", "silver"), case("30", "green")
    rows, count = ranked([a, d, c, b], {"30"})
    assert rows == [b, c] and count == {"english": 2}


def test_origin():
    assert max(n for _, _, n in SEARCH) == 25 and "tagged" not in address("chinese", None, 1)
    a = subset(dict(title="sample", extra=0, owner=dict(display_name="a", link="b", user_id=100)))
    assert a["author"] == dict(display_name="a", link="b") and "extra" not in a
