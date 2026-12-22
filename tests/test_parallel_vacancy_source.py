from research.parallel_vacancy import source as s


def pair(i="1", absent=False):
    r = dict(publisher_id=i, question=i + " first", passage="English", absent=absent)
    v = dict(
        id=i,
        question=i + " 题",
        context="中文",
        context_en=r["passage"],
        question_en=r["question"],
        answers=dict(text=[] if absent else ["文"], answer_start=[] if absent else [1]),
        is_impossible=absent,
    )
    return r, v


def test_alignment():
    r, v = pair()
    assert s.align(r, v, {})[0]["sites"] == [[1, 2]]
    assert not s.align(r, v, {"previous_question": {s.stamp(v["question"])}})[0]
    assert not s.align(r, v, {"transfer_passage": {s.stamp(v["context"])}})[0]
    assert s.align(r, dict(v, question_en="changed"), {})[1] == "source"
    assert s.align(r, dict(v, is_impossible=True), {})[1] == "label"
    assert s.align(r, dict(v, context="文中"), {})[0] is None
    r, v = pair(absent=True)
    assert s.align(r, v, {})[0]["sites"] == []


def test_grouping():
    y = [pair(str(j), j % 2 != 0) for j in range(7)]
    x = [r for r, v in y]
    m = {j: s.align(r, v, {})[0] for j, (r, v) in enumerate(y)}
    m[3]["passage"] = "不同"
    both, groups, info = s.grouping(x, m)
    assert info["pairs"] == 2 and info["paired_pages"] == 1 and info["split"] == 1
    assert (groups[:, 2:] - groups[:, :2] == 7).all()
    assert 3 not in groups and len(set(groups.flatten())) == 8
    for a, b, c, d in groups:
        assert (
            not both[a]["absent"]
            and both[b]["absent"]
            and not both[c]["absent"]
            and both[d]["absent"]
        )
    assert (s.grouping(x, dict(reversed(list(m.items()))))[1] == groups).all()
    assert s.grouping(x, {})[1].shape == (0, 4)
