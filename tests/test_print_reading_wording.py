from research.print_reading import wording as w


def test_distinguish_words_from_numbers():
    assert w.kind("a 3", "a 3") == "identical"
    assert w.kind("a 3", "a\n3") == "spacing"
    assert w.kind("A3", "B 3") == "same_digits"
    assert w.kind("a5.8", "a 58") == "same_digits"
    assert w.kind("a05", "a 5") == "changed_digits"


def test_last_line_uses_a_number_and_a_natural_stop():
    def answer(text, stop="stop"):
        return dict(text=text, stop=stop)

    assert w.grade("zh", -1200, answer("答案\n−１,２００"))
    assert not w.grade("en", 91, answer("91\n91 apples"))
    assert not w.grade("en", 10, answer("10", "cap"))
    assert not w.grade("science", "A", answer("A. Mercury"))
    assert w.grade("science", "A", answer(" A ", "close"))
    assert not w.grade("science", "A", answer("A", "cap"))
