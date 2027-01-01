"""All occurrences, exact ordering and fronts of the two-image stream."""

from collections import Counter
from research.ink_pressure import reserve as r


def query(i, ask, *answers):
    return dict(id=i, question=ask, answers=[dict(text=x) for x in answers])


def fixture(i, body):
    return (
        r.KEY,
        i,
        body + "山水山",
        [query(1, str(i) + "甲", "山"), query(2, str(i) + "乙", "水")],
    )


def test_valid_attachments():
    pair, spans = r.pair(
        "山水山",
        [
            query(0, "一", "土"),
            query(1, "二", "川", "山"),
            query(2, "三", "水山"),
            query(3, "四", "水"),
        ],
        set(),
        Counter(),
    )
    assert [q["id"] for q in pair] == [1, 3]
    assert spans == [[(0, 1), (2, 3)], [(1, 2)]]


def test_duplicate():
    rows = [
        fixture(0, "金" * 47 + "土"),
        fixture(1, "草" + "金" * 47),
        fixture(2, "日" * 46),
        fixture(3, "木" * 46),
    ]
    selected, cnt = r.select(rows, {2}, {r.src.old.norm("3甲")})
    assert (
        cnt["eligible"] == 1
        and cnt["prior_query"] == 1
        and cnt["previous_page"] == 1
        and cnt["duplicate"] == 1
    )
    assert selected[0][0]["id"] == min(r.src.uid(r.KEY, x[2]) for x in rows[:2])


def test_keep_distinct_question_pairs():
    a = fixture(5, "青")
    b = fixture(5, "曲")
    c = fixture(7, "雲")
    docs, cnt = r.select([a, b, c], set(), set())
    assert len(docs) == 2 and cnt["no_pair"] == 1
    assert len({q for d, _ in docs for q in d["questions"]}) == 4
    assert (
        r.pair(
            "山" * 951 + "水",
            [query(0, "甲" * 9, "水"), query(1, "乙", "山")],
            set(),
            Counter(),
        )
        is None
    )


def test_known_publisher_frames():
    from PIL import Image
    from io import BytesIO

    if not all((r.paper.ROOT / x).is_file() for x in r.paper.INPUTS):
        import pytest

        pytest.skip("Use python -m research.ink_pressure.paper --obtain for this check")
    r.paper.material()
    for style in r.paper.STYLES:
        text = "人\n山 水"
        blob = r.paper.photo(text, style, True, Counter())
        assert r.paper.photo(text, style, True, None) == blob
        body = Image.open(BytesIO(blob))
        assert body.width == 936 and body.mode == "L"
        point = r.paper.centres(text, style)["boxes"]
        assert len(point) == 5 and point[1] == (0, 0) and point[2][1] > point[0][1]
