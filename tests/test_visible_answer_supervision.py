import pytest
from research.visible_answer.supervision import targets, short


def test_all_references_and_ambiguity():
    assert targets("1/10, 次数１８。 18,000 … 18.0", "zh", "18") == [(8, 10), (21, 25)]
    assert targets("31 13.3 2,300 3 3.00", "en", 3) == [(14, 15), (16, 20)]
    assert targets("−２０", "zh", "-20") == [(0, 3)]
    assert targets("−２０", "zh", "20") == []
    assert targets("4.50", "en", 50) == []
    assert targets("A. Answer AAA_A", "science", "A") == [(0, 1), (14, 15)]
    assert targets("1,23 23,456", "en", "23") == []
    assert targets("１２㎏", "zh", "12") == [(0, 2)]
    with pytest.raises(ValueError):
        targets("1", "invalid", "1")
    assert short("  +３.０", "en", 3)
    assert not short("not 3", "en", 3)
    assert short("C\n", "science", "C")
    assert not short("C!", "science", "C")
