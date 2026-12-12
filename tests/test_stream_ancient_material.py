from research.stream_ancient_material import pair, partition, normalized
from research.check_stream_ancient_camera import metric, scores


def test_corpus():
    assert pair("问题1：谁？\n答案1：甲\n问题2：何处？\n答案2：京") == ["谁？", "甲"]
    assert pair("问题 1 : Who?\n答案 1 : B") == ["Who?", "B"]
    for x in [
        "问题1：错\n答案1：乙",
        "问题1：谁？\n答案1：丙\n名",
        "问题1：谁？\n答案2：名",
        "问题1：谁？答案1：乙\n答案1：乙",
        "问题1：谁？\n答案1：",
    ]:
        assert pair(x) is None


def test_title_components():
    g = partition(
        ["a", "b", "c", "d", "e", "a"], (["v", "v", "q", "z", "w", "u"], ["", "t", "t", "", "x", "x"])
    )
    assert g == ["a", "a", "a", "d", "a", "a"]
    assert normalized("天\n山  ２") == "天山2"


def test_full_cer():
    m = scores([metric("人", "天 地 人"), metric("水", "水")])
    assert m["raw"]["cer"] == 2 and m["han"]["cer"] == 1
    assert m["standard"]["f1"] == 4 / 6
