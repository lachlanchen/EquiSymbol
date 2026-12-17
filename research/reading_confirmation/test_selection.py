from research.reading_confirmation import reserve as r


def test_slab():
    s = "语" * 47
    a = "A" * 25
    b = "B" * 25
    pages = ["啊" + s, "语" * 46 + "新", a + b, "乙" * 47]
    rows = [
        dict(passage=p, question=q)
        for p, q in [(a, "问一？"), (b, "问二"), (s, "问三"), ("。".join("乙" * 47), "问四")]
    ]
    for k in [1, 2, 8]:
        seen, hits = r.course(pages, rows, k)
        assert hits == {0, 3} and seen == set(map(r.norm, ["问一", "问二", "问三", "问四"]))


def test_identity():
    s = "word " * 21
    other = "prefix" + s + "suffix"
    h = r.old.History()
    u = r.uid("en-news", s)
    assert u != r.first.uid("en-news", s) and u != r.old.uid("en-news", s)
    qs = ["What now?", "Where now?"]
    r.remember(
        h,
        [("en-news", d, s, [dict(question=q) for q in qs]) for d in ["A", "B"]],
        [dict(id=u, key="en-news", questions=qs, passage=s)],
        r.uid,
    )
    assert h.documents == set(map(r.norm, ["A", "B"]))
    assert h.overlaps(other)
    assert r.norm("What now") in h.questions


def test_faces():
    for k, s in zip(
        ("zh-reviews", "en-news"), ("星期三去书店。", "The bookstore opens on Wednesday."), strict=True
    ):
        assert r.Both(k).supports(s)
        images = [r.printer(k, v).print(s) for v in r.VIEWS]
        assert all(len(pos) == len(s) for im, pos in images)
        assert images[0][0].tobytes() != images[1][0].tobytes()


def test_exposure_before_prefix():
    from research.reading_confirmation import exposure as ex

    k = r.NAMES[0]
    x = [dict(key=k, passage="y" * 90, id=j) for j in range(70)]
    x[2]["passage"] = "1" * 46 + "!" * 50
    v, c = ex.choose(x, [True] + [False] * 69)
    assert [d["id"] for d in v] == [1] + list(range(3, 66))
    assert c[k] == dict(source=70, pretraining=1, short=1, surplus=4, kept=64)
