from research.paired_questions import emit, grade, panel, reopen, check
from collections import Counter


def test_order_preserves_each_neighbour_and_partner():
    assert emit.adjacent([[4, 9], [0, 2, 7]]) == [[8, 9, 18, 19], [0, 1, 4, 5, 14, 15]]


def test_one_condition_cannot_enable():
    def item(k):
        return {"paired": {"both-original": {"low": k, "difference": k}}}

    sections = {
        k: {v: item(0.1) for v in ("typed", "picture")}
        for k in ("en", "zh_cn", "zh_tw")
    }
    assert grade.gate(sections)
    sections["zh_tw"]["typed"] = item(0.0)
    assert not grade.gate(sections)
    sections["zh_tw"]["typed"] = item(0.1)
    sections["en"]["picture"] = item(-0.06)
    assert not grade.gate(sections)


def test_paired_surface_stop_vs_rounding():
    acc = {"same": Counter()}
    x = dict(
        output="key",
        text="abc",
        trace=[[20, 1, 0.7], [0, 1, 0.6]],
        actions=[2, 3, 4],
        stop="eos",
        widths=[3],
    )
    reopen.transitions(acc, "same", x, dict(x, trace=[[20, 1, 0.71], [0, 1, 0.6]]))
    assert (
        acc["same"]["changed"] == acc["same"]["paths"] == 0
        and acc["same"]["scores"] == 1
    )
    reopen.transitions(acc, "same", x, dict(x, stop="limit"))
    assert acc["same"]["changed"] == 1


def test_normalized_screen():
    for txt in ("Abc 2?", "Ｃ 中文 ！", "北京-vs-New York"):
        assert check.check.spell(txt) == panel.identifier(txt)
