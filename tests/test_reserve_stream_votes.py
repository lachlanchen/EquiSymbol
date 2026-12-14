import pytest
from research.reserve_stream_votes import src, flatten, address, coordinates


def test_empty_title_is_not_a_document_in_supplement():
    ps = [{"context": "prefix " + str(i), "qas": [{"question": str(i), "id": i + 1}]} for i in range(3)]
    ps[-1]["qas"][0]["question"] = "0?"
    docs = [dict(title="", paragraphs=ps)]
    assert [a[0] for a in src.census(docs)] == [0, 0, 0]
    expanded = flatten(docs)
    assert [a[0] for a in src.census(expanded)] == [0, 1, 0]
    for d, i, k, p, q in coordinates(docs):
        assert address(docs, [d, i, k]) == address(expanded, [i, 0, 0]) == (q["question"], p["context"])
    with pytest.raises(ValueError):
        flatten([dict(title="actual", paragraphs=ps)])
