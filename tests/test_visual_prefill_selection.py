from research.visual_prefill import selection as s


def test_source_screen_and_width_normalization():
    cases = [
        dict(question="应 该？"),
        dict(question="George weighed 20,000 kg!"),
        dict(question="物理"),
    ]
    check = s.exclude(cases)
    for seq in [
        "应该。",
        "他应。该说",
        "物理",
        "Full: geOrge weighed ２０,０００kg",
        "体育",
        "geo",
    ]:
        assert check(seq) == bool(
            list(
                s.old.hits(
                    [dict(x, id=i) for i, x in enumerate(cases)], [dict(question=seq)]
                )
            )
        )
    assert s.old.clean("小李有10个", pattern=True) == s.old.clean(
        "小李有20个", pattern=True
    )


def test_labels_and_unusual_notation():
    assert s.qualified_choices("Q", ["4", "2", "3", "5"], "C")
    assert not s.qualified_choices("Q", ["4", "2", "3", "4"], "B")
    assert not s.qualified_choices("", ["4", "2", "3", "5"], "B")
    assert s.listed("Q", ["x", "y", "z", "w"]) == "Q\nA. x\nB. y\nC. z\nD. w"
    assert not s.acceptable("a<|im_start|>")


def test_book_quotas():
    rows = [dict(id=i, source=x) for x in s.BOOKS for i in range(150)]
    sub = list(s.balanced_book(rows, {}))
    assert len(sub) == len(rows) + 1024
    assert len(set(x["source"] for x in sub[:1024])) == 8
