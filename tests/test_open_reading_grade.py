from research.open_reading import grade as g


def test_group_weight_and_failures():
    # One short article had one page, the other article two pages.
    cases = []
    for i in range(3):
        for j in range(2):
            wins = int(i > 0)
            arms = {
                k: dict(
                    exact=wins * (k == "print"),
                    f1=0.0,
                    wall_ms=60.0,
                    count=3,
                    literal=1,
                    unavailable="interval" if k == "donor" else None,
                )
                for k in g.CONDITIONS
            }
            cases.append(
                dict(
                    arms=arms,
                    group=int(i > 0),
                    pid=i,
                    side=j,
                    question=g.distance(None, "Why?"),
                    page=g.distance({"text": "  春 "}, "春"),
                )
            )
    got = g.report(cases)
    assert (got["n"], got["pairs"], got["titles"]) == (6, 3, 2)
    assert got["arms"]["print"]["both"] == 2
    assert got["arms"]["donor"]["failures"] == {"interval": 6}
    assert got["printed_minus"]["companion"] == dict(
        gains=4, losses=0, mean=4 / 6, ci=[0, 1]
    )
    assert not got["quantitative_pass"]
    assert got["question"]["cer"] == 1
    assert got["page"]["compact_edits"] == 0
    assert got["page"]["edits"] == 9


def test_word_and_han_mark_scoring():
    assert g.judge("The sea, a sky", ["the sea sky", "green"], "en") == dict(
        exact=1, f1=1
    )
    assert g.judge(None, ["The sea"], "en") == dict(exact=0, f1=0)
    assert g.judge("This", ["Thus"], "en") == dict(exact=0, f1=0)
    assert g.judge("上海", ["沪", "上海市"], "zh") == dict(exact=0, f1=0.8)
    assert g.judge("３时３０分。", ["3时30分"], "zh") == dict(exact=1, f1=1)


def test_sorted_units_independent_implementation():
    from research.open_reading.check import score

    for lang, x, y in [
        ("en", "the eagle, eagle", ["a bird", "eagle bird"]),
        ("zh", "9 月", ["九月", "夏"]),
        ("en", "", ["an oak"]),
    ]:
        expected = g.judge(x, y, lang)
        a, b = score(x, y, lang)
        assert a == expected["exact"] and abs(b - expected["f1"]) < 1e-12
