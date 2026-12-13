"""Two-cell geometry, overlapping rows, and cross-book exclusion."""

from research.stream_entry_inventory import BOOKS, inspect_record, select, partition, donors


def sample(**kwargs):
    row = dict(
        headword="sample",
        cells=["sample＊＊\n［sæmpl］", "例子词头的测试资料"],
        cell_bboxes=[[0.04, 0.1, 0.22, 0.16], [0.25, 0.101, 0.9, 0.2]],
    )
    return {**row, **kwargs}


def test_merged():
    assert inspect_record(sample()) is None
    assert inspect_record(sample(headword="sam"))
    for s in ("sample\n[phonetic]\nlater", "sample\nadjacent", "sample • word", "sample1"):
        assert inspect_record(sample(cells=[s, sample()["cells"][1]]))
    assert (
        inspect_record(sample(cell_bboxes=[[0.07, 0.1, 0.19, 0.14], [0.18, 0.1, 0.8, 0.18]])) == "lanes"
    )


def item(word, y):
    return {
        "word": word,
        "right": [0.3, y, 0.8, y + 0.1],
        "left": [0.1, y, 0.2, y + 0.025],
        "index": round(y * 100),
    }


def page(n, words, b=0, more=()):
    return dict(
        book=BOOKS[b],
        page=n,
        heads=list(words) + list(more),
        rows=[item(w, 0.1 + i * 0.12) for i, w in enumerate(words)],
    )


def test_drop_both_overlapping():
    rows = select(
        [item("bar", 0.1), item("foo", 0.15), item("baz", 0.24), item("qux", 0.5), item("qux", 0.8)]
    )
    assert [r["word"] for r in rows] == ["baz"]


def test_splits():
    ans = partition(
        [
            page(11, ["absent", "seen"]),
            page(18, ["novel", "novelty", "delta"]),
            page(17, ["seen", "absent", "foo", "bar", "novel"], 1),
        ]
    )
    assert [r["word"] for r in ans["test"][0]["rows"]] == ["foo", "bar"]


def test_donors():
    a = page(17, ["ant", "term"], more=["bar"])
    b = page(34, ["bar", "cars"])
    c = page(51, ["owl", "gnat"])
    d = page(17, ["hen", "dog"], 1)
    donors([a, b, c, d])
    assert a["rows"][0]["missing"]["word"] == "owl"
    assert a["rows"][1]["missing"]["word"] == "cars"
    assert d["rows"][0]["missing"] is None
