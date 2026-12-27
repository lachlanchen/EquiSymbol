from research.screen_glass.reserve import address, norm, pair, pieces


def vote(text, pos):
    return dict(text=text, answer_start=pos)


def item(k, *choices):
    return dict(question=k, id=k, is_impossible="false", answers=list(choices))


def test_validated_distinct_locations():
    a = "零號箱在北門，二號箱在南門。"
    q = item("零號箱在哪裡？", vote("北門", 4), vote("北門", 4), vote("南門", 11))
    assert address(a, q) == (4, 6)
    assert address(a, item("哪些？", vote("南門", 11), vote("北門", 4))) is None
    assert address(a, item("哪裡？", vote("北門", 3))) is None
    assert address("甲 乙、甲乙", item("詞", vote("甲 乙", 0))) is None
    assert address("aaaa", item("letters", vote("aaa", 0))) is None
    no = item("二號箱在哪裡？", vote("南門", 11))
    p = dict(context=a, qas=[q, q, dict(q, question="第一個箱在哪裡？"), no])
    assert [x[1] for x in pair(p, set())] == [q["id"], no["id"]]
    assert pair(p, {norm(no["question"])}) is None
    assert address("yes", item("yes", vote("yes", 0))) is None


def test_boundaries():
    assert norm("！Ａ a ，□_Ｂ") == norm("aaB")
    x = "甲" * 46
    assert not pieces(x) and pieces(x + "乙") == {x + "乙"}
    assert pieces("丙" + x + "乙丁") & pieces(x + "乙") == {x + "乙"}
