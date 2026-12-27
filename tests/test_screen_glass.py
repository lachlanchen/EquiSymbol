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


def test_transform_keeps_width_and_columns():
    import torch
    from research.screen_glass.fit import transform

    torch.manual_seed(17)
    x = torch.zeros(64, 32, 128, dtype=torch.uint8)
    x[:, 6:27, 31:37] = 211
    y = transform(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert (y.amax(1) == x.amax(1)).all() and (y != x).any()


def test_physical_reference_and_erasures():
    from research.screen_glass import glass

    p, q = "设备在深圳湾附近。", "设备在哪里？"
    x = glass.read(glass.physical(p, q))
    assert x.width == 1024
    gold = glass.target(p, q, (3, 6))
    assert gold.shape == (x.height, x.width, 3)
    assert (gold < 255).any()


def test_visibility_with_antialias_and_gaps():
    import numpy as np
    from research.screen_glass import grade

    page = np.full((9, 30, 3), 255, np.uint8)
    page[1:8, 3:6] = 0
    page[3, 7] = 254
    page[1:8, 11:15] = 30
    page[1:8, 23:27] = 10
    answer = np.full_like(page, 255)
    answer[:, :15] = page[:, :15]

    def check(boxes, span):
        return grade.exact(
            answer, page, dict(passage=boxes, status="complete", span=span)
        )

    good = [(1, 0, 9, 9), (9, 0, 16, 9), (18, 0, 29, 9)]
    assert check(good, (0, 2)) == (True, True)
    assert check(good, (1, 2)) == (False, True)
    assert check(good, (0, 3)) == (False, True)
    assert check([(1, 0, 7, 9), *good[1:]], (0, 2)) == (False, False)
    assert check([good[0], (7, 0, 16, 9), good[2]], (0, 2)) == (True, True)


def test_endpoints_document_and_erasure():
    from research.screen_glass import grade, recount

    items = []
    n = 64
    for i in range(n):
        for j in (0, 1):
            for view in grade.g.VIEWS:
                claim = {}
                for name, win in [
                    ("basic", i < 8),
                    ("adapted", i < 24),
                    ("plane", i < 17),
                    ("basic_erased", i < 4),
                    ("adapted_erased", i < 3),
                ]:
                    if view == "reference" and name.endswith("_erased"):
                        continue
                    claim[name] = dict(
                        correct=win or not j and not name.endswith("_erased"),
                        possible=True,
                        status="complete",
                    )
                items.append(dict(i=i, j=j, doc=str(i), view=view, verdict=claim))
    report = grade.aggregate(items, n)
    assert report["supported"] and report["parity"]
    assert report["totals"]["adapted"]["success"] == 24
    assert report["first"]["gain"] == "8"
    hits = {}
    for r in items:
        for name, v in r["verdict"].items():
            hits.setdefault((name, r["view"]), {})[r["i"], r["j"]] = int(v["correct"])
    assert recount.compare(hits, dict(report, documents=n)) == 8


def test_direct_independent_paint():
    from research.screen_glass import glass, recount

    text, question = "清晨，候车室开门了。", "什么地方开了门？"
    expected = glass.target(text, question, [3, 6])
    assert recount.paints(
        "reference", None, text, dict(text=question, left=3, right=6), glass.physical(text, question)
    ) == glass.c.digest((255 - expected).tobytes())
