"""Each draw keeps both questions, or both views, of one item together."""

from research.open_quote import grade as g


def mark(y, loc=0):
    return dict(
        ok=y,
        exact=y,
        located=loc,
        show=y,
        decline=1 - y,
        failure=0,
        limit=0,
        f1=float(y),
    )


def test_cluster():
    rows = []
    for n in range(2):
        for j in range(2):
            ways = {
                name: mark(
                    int(name == "shared" or n == 1), j if name == "shared" else 0
                )
                for name in g.SET
            }
            rows.append(dict(group=n, pair=n, positive=True, answers=ways, anonymous=n))
    a = g.compare(rows)
    assert a["groups"] == 2 and a["exposed"] == 2
    assert a["against"]["free"]["exact"] == dict(
        gain=2, loss=0, delta=0.5, low=0.0, high=1.0
    )
    assert a["against"]["barrier"]["located"] == dict(
        gain=2, loss=0, delta=0.5, low=0.5, high=0.5
    )
    assert a["answers"]["shared"]["both"] == 2 and a["answers"]["frozen"]["both"] == 1


def test_acknowledge_rejected():
    arm = dict(
        text="", local=0, stop="eos", status="declined", glyphs=0, unread=0, error=None
    )
    which = g.features(arm, [], False, dict(ok=1, exact=0, f1=0.0))
    assert which["decline"] and not which["exact"] and not which["wrong"]
    arm.update(status="answer", text="ó", local=1, glyphs=1)
    answer = g.features(arm, ["ó"], True, dict(ok=1, exact=1, f1=1.0))
    assert answer["copied"] == answer["raw"] == answer["exact_raw_copy"] == 1
    answer = g.features(arm, [], False, dict(ok=0, exact=0, f1=0.0))
    assert answer["quoted"] == 1 and answer["copied"] == 0 and answer["wrong"] == 1


def test_thresholds():
    primary = dict(
        groups=123,
        rows=246,
        answers={"barrier": dict(exact=109), "named": dict(exact=182)},
        against={arm: dict(exact=dict(low=0.001)) for arm in g.OTHER},
    )
    secondary = dict(
        groups=128,
        rows=256,
        against={
            arm: {k: dict(delta=0.003) for k in ("exact", "located")} for arm in g.OTHER
        },
    )
    languages = ["vi", "de", "es"]
    panels = dict(traditional=primary, **{k: secondary for k in languages})
    assert g.decision(panels, languages)["all_pass"]
    primary["against"]["free"]["exact"]["low"] = -0.03
    assert not g.decision(panels, languages)["noninferior"]
    primary["against"]["frozen"]["exact"]["low"] = 0
    assert not g.decision(panels, languages)["learned"]
    secondary["against"]["barrier"]["located"]["delta"] = 0
    assert not g.decision(panels, languages)["transfer"]["vi"]
