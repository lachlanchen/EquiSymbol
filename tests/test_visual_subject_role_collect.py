from research.visual_subject_role import collect as s
import pytest


def test_one_source_only():
    assert s.filter_one("stack", "Is there an early form of 木?") is None
    assert s.filter_one("search", "我\n会写字") == "size"
    assert s.filter_one("search", "好怎么念") is None
    assert s.filter_one("search", "数学题") == "cue"
    assert s.filter_one("search", "我的网址www.example.com") == "web"
    assert s.filter_one("stack", "What is its history?") == "absent"
    with pytest.raises(ValueError):
        next(s.baidu(None, "test"))


def test_unique_and_ranked():
    seen = set()
    a, n = s.sample("stack", [(8, " 日  or 月"), (4, " 日 or 月 "), (10, "想")], seen)
    assert [v["rank"] for v in a] == sorted([s.rank("stack", 8), s.rank("stack", 10)])
    assert n == dict(n=3, duplicate=1, screened=2, review=2)
    b, m = s.sample("zhidao", [(2, "想 ")], seen)
    assert not b and m["duplicate"] == 1
