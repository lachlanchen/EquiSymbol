from research.visible_subject import frames, questions, sentence_frames as fixed


def test_space_between_verb_and_object():
    a, b = frames.pools("en")
    x, y = fixed.pools("en")
    triples = list(fixed.english())
    assert [k for k, _, _ in triples] == a
    assert len(a) == len(x) == 3024 and b == y
    assert len(set(x)) == len(x)
    for old, new, _ in triples:
        assert old.replace(" ", "") == new.replace(" ", "")
        assert new.count(" ") == old.count(" ") + 1
        assert new.count("@") == 1 and "  " not in new
    assert (
        "On this page, we need to compare the different ways to write @ over time." in x
    )
    assert "Can you illustrate @." in x
    held = {q for pair in questions.EN for q in pair}
    assert held.isdisjoint(set(a) | set(b) | set(x))


def test_unchanged_character_spacing():
    assert fixed.pools("zh") == frames.pools("zh")
