import itertools
from research.linked_pages import science as s


def test_visible_order_is_invariant_to_key_and_field_order():
    first = None
    for values in itertools.permutations(("water", "Zeus", "rain", "food")):
        row = dict(
            zip(("distractor2", "distractor1", "distractor3", "correct_answer"), values)
        )
        observed = s.option_order("why?", s.visible_choices(row))
        if first is None:
            first = observed
        assert observed == first
    assert len(set(first)) == 4


def test_keep_repeated_answer_strings():
    assert s.option_order("?", ["a", "a", "b", "b"]).count("a") == 2
