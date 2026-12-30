import pytest
from research.two_questions.registered import project


def test_keep_registered_source_order():
    docs = [
        dict(key="a", id=str(i), passage="words" + str(i), questions=["x", "y"])
        for i in range(4)
    ]
    gold = [dict(key="a", id=str(i), targets=[i]) for i in reversed(range(4))]
    licensed = [docs[2], docs[1]]
    assert project(licensed, docs, gold) == [gold[1], gold[2]]
    with pytest.raises(ValueError):
        project(licensed + licensed, docs, gold)
    with pytest.raises(ValueError):
        project(licensed, docs, gold + gold)
    with pytest.raises(ValueError):
        project(licensed, docs, gold[:-1])
    with pytest.raises(ValueError):
        project([dict(docs[0], questions=["y", "x"])], docs, gold)
    with pytest.raises(ValueError):
        project(licensed, docs, [dict(gold[0], key="b"), *gold[1:]])
    with pytest.raises(ValueError):
        project(licensed, docs[:-1], gold)
