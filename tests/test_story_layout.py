from collections import Counter
import pytest
from research.story_layout import printer as ink, emit, grade, reserve


def test_keep_the_line_break_and_indent():
    subject = "山\n\n水\t日\n"
    cells, y, stats = ink.compose(subject, "basic", True)
    assert stats == Counter(line_breaks=3, tabs=1)
    assert y == 36 + 37 * 3
    assert cells[0][:3] == (18, 36, "山")
    assert cells[1][:3] == (18, 110, "水")
    step = round(cells[2][3].getlength(" ")) * 4
    assert cells[3][0] > cells[2][0] and (cells[3][0] - 18) % step == 0
    assert "".join(c for x, y, c, f in cells if c != " ") == "山水日"


@pytest.mark.parametrize("face", ink.FACES)
def test_no_change_without_whitespace(face):
    s = "一路看花，雨后风轻。" * 8
    a, n = ink.paint(s, face + "_original")
    b, m = ink.paint(s, face + "_flow")
    assert n["wraps"] > 0 and n == m and a == b
    original, j = ink.paint("一\t二\n三", face + "_original")
    reflowed, k = ink.paint("一\t二\n三", face + "_flow")
    assert j["visible"] == k["visible"] == 3 and original != reflowed


def test_source_names_stay_separate():
    class Ink:
        def stamp(self, x):
            if x in "日月。":
                return True

    assert reserve.rejected("日\n月\t\n。", Ink()) == (9, 10)
    assert reserve.rejected("日月。", Ink()) == ()
    with pytest.raises(ValueError):
        ink.compose("日\U0010ffff", "basic", False)


def test_schedule_and_fixed_paired_recount():
    docs = [
        dict(
            id=str(i),
            ordinal=i,
            donor=(i + 1) % 3,
            passage="一\n二" + str(i),
            questions=["一", "二"],
        )
        for i in range(3)
    ]
    photos = {(i, v): f"{v}-{i}".encode() for i in range(3) for v in ink.VIEWS}
    records = []
    for (method, swapped, j), (page, view, arm, source, qs) in emit.schedule(
        docs, photos
    ):
        i = page["ordinal"]
        if method == "type":
            assert source == "一 二" + str(i) and arm == "clean"
        else:
            assert source == photos[(j, view)] and arm == "typed"
        if swapped:
            assert j != i and method == "hands" and view.endswith("_original")
        right = not swapped and (view == "type" or method == "cross")
        action = dict(
            exact=right, f1=float(right), delivered=True, readable=True, learned=False
        )
        records.append(
            dict(
                i=i,
                view=view,
                trial=method + ("_other" if swapped else ""),
                events=[action, action],
                changed=False,
                seconds=1.0,
                opened=0.5,
                both=right,
                marks=3,
                edits=0 if right else 3,
            )
        )
    assert len(records) == emit.total(len(docs)) == 102
    summary, delta = grade.summarize(records, 3)
    assert summary["print"]["cross"]["all"]["hits"] == 6
    assert summary["writing"]["hands_other"]["all"]["views"] == 6
    assert delta["writing"]["cross-row"]["edit_reduction"] == [1.0, 1.0, 1.0]
    assert not grade.decide(3, delta)["qualified"]
    assert grade.decide(48, delta)["interaction"]
    delta["writing"]["cross-cover"]["exact"][1] = 0
    assert not grade.decide(48, delta)["interaction"]
