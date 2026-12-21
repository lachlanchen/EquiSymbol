from research.visual_calibration import grade as g
from research.visual_calibration import seal


def cases():
    for i in range(18):
        for neg in (False, True):

            def item(k):
                failed = i == 7
                return dict(
                    failure="camera" if failed else None,
                    accepted=not failed and (k != "primary" or not neg),
                    exact=not (neg or failed),
                    spelled=not (neg or failed),
                )

            yield dict(
                id=str(i) + str(neg),
                visual_group=0,
                domain="squad",
                kind="dev",
                overlap={},
                language="en",
                passage=str(i),
                group=str(i // 2),
                absent=neg,
                answers={v: {k: item(k) for k in g.ARMS} for v in g.VIEWS},
            )


def test_matched():
    x = g.assess(list(cases()), "en", 79)
    assert x["pairs"] == 18 and x["summary"]["families"] == 9
    for z in x["intervals"].values():
        m = z["methods"]["primary"]
        assert m["refusals"] == m["locations"] == m["pairs"] == 17
        assert m["failures"] == 2
        assert m["retention"]["value"] == 1
        assert z["factors"]["utility"]["interaction"]["value"] == 17 / 36
        assert z["minus"]["original"]["utility"]["value"] == 17 / 36


def test_score_replay():
    row = dict(
        failure=None,
        detected=2,
        left=1,
        right=2,
        boxes=[[2, 2, 3, 5]],
        holes=[],
        spelling="a",
        original="one",
        working="two",
        scores={"separated": 1.0, "confidence": 1.0, "separated_presence": 0.0},
    )
    cuts = dict(
        hit=[0.5] * 2,
        product=[0.1] * 2,
        common=0.1,
        mass=[0.5] * 2,
        confidence=0.5,
        common_hit=0.5,
        presence=0.2,
        original=0.5,
    )
    actions = seal.qv.compare(1, row["scores"], cuts)
    assert seal.agree(row, row | {"choices": actions}, 1, cuts) == (True, True, 0.0)
    assert seal.agree(row, row | {"original": "two", "choices": actions}, 1, cuts) == (
        False,
        True,
        0.0,
    )
    assert seal.agree(row, row | {"choices": actions | {"primary": True}}, 1, cuts) == (
        True,
        False,
        0.0,
    )


def test_pooled():
    rows = []
    for i in range(20):
        for absent in (0, 1):
            rows.append(
                dict(
                    language="en",
                    domain="squad",
                    page=str(i),
                    panel=int(i >= 10),
                    capped=i == 5 and not absent,
                    complete=i != 5,
                    reader=0.125,
                    general=14.0,
                    absent=bool(absent),
                    reader_hit=not absent,
                    reader_no=absent,
                    general_hit=not absent and i != 5,
                    general_no=absent,
                    reader_failed=False,
                    general_failed=False,
                    general_wide=False,
                )
            )
    p = g.speed_summary(rows, "en", 109)
    from research.visual_calibration import recount as v

    assert max(v.speed(rows, "en", p, 109)) < 1.0e-10
    assert (
        p["pages"] == 20
        and p["full"]["questions"] == 40
        and p["uncapped"]["questions"] == 39
    )
    assert p["passes"] and p["uncapped"]["ratio"]["value"] == 112.0
    assert p["full"]["reader_minus_general"]["value"] > 0


def test_independent():
    from research.visual_calibration import recount as v

    rec = list(cases())
    z = g.assess(rec, "en", 201)
    err = v.answers_for(rec, "en", z, 201)
    assert err and max(err) < 1.0e-10
