from research.script_history.omissions import events


def test_exclusive_order_errors():
    result = events(list("abc"), list("cba"), True)
    assert (
        result["only_order"] and result["exact_reverse"] and result["set_in_any_order"]
    )
    for k in ("aba", "ab", "abcd", "zcb", "bb", ""):
        result = events(list("abc"), list(k), True)
        assert not result["exact"] and not result["only_order"]
    result = events(["X", "A"], ["A", "Z", "Z"], True)
    assert result["repeats"] and result["extra_copies"] == 1
    assert result["foreign"] == 2 and result["lost"] == 1
    assert not events(["a"], ["a"], False)["exact"]
