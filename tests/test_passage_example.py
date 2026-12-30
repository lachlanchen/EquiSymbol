"""Check the public inputs and scoring independently of the served model."""

from research.passage_application import examples as examples
from radial.ilm.tokens import Pieces


def test_exact_and_decimal():
    assert examples.equal("  A reader.  ", "a reader")
    assert examples.equal("0.007.", "0.007")
    assert not examples.equal("0,007", "0.007")
    assert not examples.equal("0007", "0.007")
    assert not examples.equal(None, "")


def test_original_publication_and_input_layers():
    sources = examples.c.read(examples.A / "questions.json", examples.ITEMS)
    assert len(sources) == 6
    for row in sources:
        text = examples.input_values(row, "typed", None)
        ids = examples.input_values(row, "ids", None)
        assert len(text) == 3 and all(v for v in text)
        assert [Pieces.native(v).text for v in ids] == text
        assert "**" not in text[0]
        assert all(expected in text[0] for _, expected in row["queries"])


def test_order_preserves_failures_and_distinguishes_methods():
    records = []
    for method in examples.METHODS:
        for i in range(12):
            reading = dict(
                page="p",
                query="q",
                answer="a",
                original=str(i),
                box=[[0, 0, 1, 1]],
                text="abc",
                stop="quote",
            )
            records.append(
                dict(
                    key="doc" + str(i // 2),
                    position=i % 2 + 1,
                    method=method,
                    correct=True,
                    reading=reading,
                )
            )
    one = records[12]
    one["reading"]["box"][0][1] = 1
    miss = records[-12]
    miss.pop("reading")
    miss.update(error="Failed to upload", correct=False)
    counts, compared = examples.aggregate(records)
    assert compared["ids"]["box"] == 11 and compared["ids"]["text"] == 12
    assert counts["picture"] == dict(ready=11, exact=11)
    assert examples.nominated(records) == {"miss": miss, "exact": records[-11]}
