from research.separate_words import score, recount, seal


def box(left, t, r, b):
    return [left, t, r, t, r, b, left, b]


def ret(x):
    return dict(box=[x, 0, x + 10, 10])


def test_separating_axes():
    for lo, high, expected in (
        (4, 6, False),
        (9, 20, False),
        (10, 12, True),
        (0, 10, False),
        (5, 5, True),
    ):
        a, b = map(recount.hull, (box(0, 0, 10, 10), box(lo, 1, high, 9)))
        assert recount.apart(a, b) == expected and recount.apart(b, a) == expected
    a, b = map(recount.hull, ([0, 0, 6, 0, 0, 6, 0, 6], [1, 6, 7, 6, 7, 0, 7, 0]))
    assert recount.apart(a, b)


def test_both_credits_and_intervals():
    cases = []
    p = (0, 1)
    for i in range(31):
        shift = [0, 5, 10, 20][i % 4]
        truth = [
            dict(answer=str(x), evidence=box(x, 0, x + 10, 10)) for x in (0, shift)
        ]
        rec = dict(
            turns=[dict(rgb=i // 2)] * 2,
            language="zh",
            arms={
                m: dict(
                    independent=[ret(i % 2 * 10), ret(0)],
                    separated=None if m == "blank" else [ret(0), ret(10)],
                )
                for m in seal.MODES
            },
        )
        g = score.evaluate(p, rec, truth)
        cases.append((g, recount.audit(p, rec, truth, g)))
    section = score.group([g for g, _ in cases], 525)
    assert section["photos"] == 16 and section["pairs"] == 31
    assert section["counts"]["question"]["separated"]["strict"] == 8
    assert section["counts"]["blank"]["separated"]["no_return"] == 31
    assert recount.recompute(cases, section, 525)[0] == 27
    assert recount.recompute([], score.group([])) == (0, 0)
