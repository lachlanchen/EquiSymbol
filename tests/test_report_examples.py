"""A second illustration of the same report shares one limit on quoting it."""

from collections import Counter
from research.visual_desk.nhc_examples import add_words


def test_shared_budget_does_not_truncate_evidence():
    seen = Counter()
    assert add_words(seen, 2, "the first few words", 6)
    assert not add_words(seen, 2, "the next three", 6)
    assert add_words(seen, 2, "two more", 6)
    assert not add_words(seen, 2, "any more", 6)
    assert add_words(seen, 4, "other source", 6)
    for x in ["", None, " " * 12, "x" * 151]:
        assert not add_words(seen, 3, x)
    assert seen == {2: 6, 4: 2}
