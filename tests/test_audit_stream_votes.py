from research.audit_stream_votes import areas, all_positions, Windows, src, first


def test_independent_components_and_repeated_shapes():
    texts = ["a" * 64 + "x", "x" + "a" * 64, "b", "c"]
    paras = [
        dict(context=t, qas=[dict(id=i, question=q)])
        for i, (t, q) in enumerate(zip(texts, ["one", "two", "two?", "three"], strict=True))
    ]
    assert areas([dict(paragraphs=paras)]) == {0: 0, 1: 0, 2: 0, 3: 3}
    s = src.Shaper()("天晴 天晴")
    assert [i[:2] for i in all_positions(s, ["晴", "天晴", " "])] == [[0, 2], [1, 2], [3, 5], [4, 5]]


def test_full_windows_match_anchor_and_all_substrings():
    parts = [("a", "雪" * 80), ("AB!", "明天"), ("今天", "abc" + "雪" * 62), ("hi", "名")]
    original = first.Index(parts)
    replay = Windows(parts)
    passages = [dict(context="abc" + "雪" * 70, qas=[dict(question="aB")])]
    assert replay.plain(passages) == original.original(passages)
    data = [(first.chats.key("今天"), ["ab", "今天的天气是晴天", "雪" * 65])]
    assert replay.packed(data) == original.episodes(data)
