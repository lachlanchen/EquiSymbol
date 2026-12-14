import pytest
from research import score_stream_written_illustrations as g


def test_failed_search_does_not_count_as_an_article():
    for k in ("no_request", "absent", "too_long"):
        assert g.visit_info(dict(status=k, record="unexpected"))["record"] is None
    with pytest.raises(ValueError):
        g.visit_info(dict(status="found", source="text", record="unexpected"))
    with pytest.raises(ValueError):
        g.visit_info(dict(status="retry"))
    title = g.visit_info(dict(status="found", fields=["ink", "entry"], record="r", source="s"))
    assert title == dict(key="ink", record="r")


def test_article_pairing():
    def metrics(x):
        return {
            name: x
            for name in ("main", "pictures", "grounded", "tone", "name", "literal", "full_statement")
        }

    rows = [
        dict(
            example=i,
            index=i // 4,
            language=g.former.LANGUAGES[i // 2 % 2],
            layout=layout,
            status="no_request" if layout == "compact" else "given",
            stop="eos",
            prior=metrics(False),
            writer=metrics(layout != "compact"),
        )
        for i in range(12)
        for layout in g.LAYOUTS + ("compact",)
    ]
    summary, gate = g.compare(rows)
    assert all(gate.values())
    assert summary["both"]["every_layout"]["writer"] == 12
    assert summary["en"]["intact"]["paired"]["main"]["units"] == 3
    assert summary["zh"]["compact"]["unaided"]["other"] == 6
    with pytest.raises(ValueError):
        g.compare(rows[1:])
    with pytest.raises(ValueError):
        g.compare(rows + rows[:1])
    assert g.former.correct({"reverse": True}, "substitute", ["a", "b", "c"], [0, 2]) == ["a", "b"]
