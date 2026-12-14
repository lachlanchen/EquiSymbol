import pytest
from radial import stream_state_reader as read
from research import check_stream_state_pointer as independent

grade = independent.grade


def test_occurrences_include_overlaps_and_unicode_scalars():
    text = "𠮷𠮷𠮷bookbook"
    ranges = grade.occurrences(text, ["𠮷𠮷", "book", "book"])
    assert ranges == [(0, 2), (1, 3), (3, 7), (7, 11)]
    for a, b in [(0, 1), (0, 2), (0, 4), (6, 8), (7, 10), (5, 11)]:
        rec = dict(valid=True, left=a, answer_length=b - a, literal=(a, b) in ranges)
        stats = grade.overlap(rec, ranges)
        independent.coverage(rec | stats, text, ["𠮷𠮷", "book"])
        if (a, b) == (6, 8):
            assert stats["overlap"] == 0.2 and not stats["contains"] and not stats["inside"]


def test_separate_single_and_double_law():
    items = []
    for j in range(6):
        y = dict(
            exact=True,
            literal=True,
            spelling=True,
            normalized=True,
            collision=False,
            other=False,
            valid=True,
            unencoded=False,
            touches=True,
            contains=True,
            inside=True,
            edits=0,
            characters=3,
            reading_edits=0,
            reading_characters=3,
            changed=0,
            overlap=1.0,
            sha256=str(j),
        )
        item = dict(
            doc=j // 2,
            slot=j % 2,
            task="new",
            lang="en",
            view="typed",
            needs_ink=False,
            arms={k: y.copy() for k in grade.ARMS},
        )
        if j % 2 == 0:
            item["arms"]["native"].update(exact=False, spelling=False, reading_edits=1, changed=1)
        if j == 1:
            item["arms"]["combined"]["exact"] = False
        items.append(item)
    results = grade.summary(items)
    d = results["differences"]["combined/native"]
    assert d["up"] == 3 and d["down"] == 1 and d["gains"] == 2 and d["losses"] == 0
    assert d["paired"]["delta"] == 2 / 3
    assert d["single"]["delta"] == 1 / 3
    assert independent.recount(items, {"all": {"en": {"typed": results}}}) == dict(
        totals=152, intervals=20
    )
    results["interaction"]["single"]["upper"] += 0.001
    with pytest.raises(ValueError):
        independent.recount(items, {"all": {"en": {"typed": results}}})


def test_unknown_reader_fails_before_asset_lookup():
    with pytest.raises(ValueError, match="Unknown observation"):
        read.restore("typed", "0" * 64, "cpu")
