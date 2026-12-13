import pytest
from research.grade_stream_flow import sheet, gates, edit, details, differences
from research import read_stream_flow as out
from research.train_stream_flow import schedule


def test_exact_line_boundary():
    text = "line 1\ncontinued\n\nnew"
    m = edit(text, "line 1 continued\n\nnew")
    assert m["retained"] == 2 and m["edits"] == 1 and m["returns"] == 2
    assert edit("\n", "")["retained"] == 0
    single = differences([0, 0, 0])
    assert single["interval"] == [0.0, 0.0] and single["ties"] == 3
    assert schedule(0, 40) == 0.004
    assert schedule(39, 40) == 0.0002


def test_from_positions_to_page():
    gold = [dict(text="A page\n汉字", collection="unseen")]
    rows = [
        dict(
            id=0,
            style=q,
            versions={
                m + "-" + s: (gold[0]["text"] if m == "learned" else "A\npage\n汉\n字")
                for m in out.flow.POLICIES
                for s in out.SENSORS
            },
        )
        for q in out.STYLES
    ]
    a = sheet(list(details(rows, gold)), [0])
    assert a["line"]["arms"]["learned"]["overall"]["correct"] == 2
    assert a["field"]["reduction"]["camera"]["positive"] == 1
    one = {"change": {"camera": differences([1])}}
    tasks = {"line": {"noisy": {"en": one, "zh": one}, "clean": {"en": one, "zh": one}}}
    assert all(gates(a, tasks).values())
    tasks["line"]["clean"]["en"] = {"change": {"camera": differences([-0.021])}}
    assert not gates(a, tasks)["can_test_option"]
    with pytest.raises(AssertionError):
        sheet(list(details(rows[::-1], gold)), [0])


def test_preserve_addresses():
    fake = dict(
        key="x",
        style="clean",
        photo="f",
        file="p",
        layout=[[(1, 5, 8, 10), "ink"], [None, "layout"], [(2, 16, 12, 24), "ink"]],
        transcript="文\n字",
        projected="文?王",
    )
    versions = out.interpret(out.flow.Model().eval(), fake)["versions"]
    assert versions["camera-field"] == "文?王"
    assert versions["join-field"] == "文王"
    assert versions["space-line"] == "文 字"
    with pytest.raises(ValueError):
        out.interpret(out.flow.Model().eval(), dict(fake, transcript="文字"))
