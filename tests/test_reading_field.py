from research.reading_field import material as m, validation


def test_complete_unique_interval():
    assert m.spans(
        ["White", "letter", "paper"], ["Letter paper", "LETTER PAPER", "lett"]
    ) == [(1, 3)]
    assert m.spans(["Same", "same", "same"], ["same same"]) == [(0, 2), (1, 3)]
    assert m.spans(["7.12", "May", "16"], ["7", "MAY 1"]) == []
    assert m.spans(["１２", "g", "Ｇ"], ["12 g", "G"]) == [(0, 2), (1, 2), (2, 3)]
    assert m.spans(["a"] * 25, [" ".join(["a"] * 25)]) == []
    assert m.spans(["abc def", "o"], ["ABC def   o"]) == [(0, 2)]


def test_pin_and_boundary():
    assert set(validation.FIELDS) == {"data_split", "image", "questionId", "question"}
    assert m.PROJECT == m.c.sha(m.projection.OUT)
    assert len(validation.official()["files"]) == 4
    assert m.rank("page", 1) != m.rank("question", 1)
    assert not m.eligible("<|")
    assert m.eligible("Which city?")
