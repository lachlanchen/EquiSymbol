import pytest
from research.calibrate_stream_nom_confidence import cutoff, mask, evaluate


def test_unmatched_does_not_train_error_rate_but_counted_in_precision():
    examples = [
        (0.91, True, True, True),
        (0.85, False, False, False),
        (0.80, True, True, False),
        (0.71, True, False, True),
    ]
    t = cutoff(examples, 97, True)
    assert t == 0.8
    labels = mask([0.91, 0.85, 0.76, 0.71], [0, 0, 0.02, 0], t)
    u = evaluate(examples, labels)
    assert (
        u["right"] == 2
        and u["named"] == 3
        and u["unmatched_named"] == 1
        and u["supplementary_right"] == 1
    )


def test_whole_ties_and_lowest_qualifying_score():
    pos = (True, True, False)
    neg = (True, False, False)
    examples = [(0.9, *pos), (0.85, *pos), (0.85, *neg), (0.8, *pos)]
    assert cutoff(examples, 80) == 0.9 and cutoff(examples, 75) == 0.8
    assert cutoff(list(reversed(examples)), 80) == 0.9
    assert cutoff(examples, 75, True) is None
    assert mask([0.5], [0.0], None) == [False]


def test_rare_failures_prevent_disclosure():
    examples = [(0.96, True, True, False)] * 200 + [(0.9, True, False, True), (0.88, True, True, True)]
    assert cutoff(examples, 97) == 0.88 and cutoff(examples, 97, True) is None
    for r in [[(0.2, False, True, True)], [(float("nan"), True, True, True)]]:
        with pytest.raises(ValueError):
            cutoff(r, 97)
    with pytest.raises(ValueError):
        mask([0.2], [-0.1], 0.5)


def test_calibration_binds_mask_and_recovers_earlier_denominators():
    from radial.stream_nom_confidence import active_rule

    for mode in ["ok", "rate", "lost", "decision", "mismatch"]:
        v = dict(pages=1, emitted=95, assigned=90, all_right=81, high_named=5, high_right=5)
        f = dict(pages=1, emitted=95, high_right=10)
        review = dict(
            authorized=True, crops=95, pages=1, freeze="A", prior="B", choice="C", threshold=0.75
        )
        r = dict(
            freeze="A",
            prior="B",
            eligible=True,
            totals=dict(primary=v),
            conditions=dict(all=True, supplementary=True, retained=True),
        )
        if mode == "rate":
            v["all_right"] = 80
        if mode == "lost":
            f["high_right"] = 11
        if mode == "decision":
            r["conditions"]["all"] = False
        if mode == "mismatch":
            review["threshold"] = 0.85
        inputs = (
            review,
            r,
            dict(choice="C", source="D", crops=95, pages=1),
            dict(choices=dict(primary=0.75)),
            dict(freeze="D", totals=dict(trained=f)),
        )
        if mode == "ok":
            assert active_rule(*inputs) == 0.75
        else:
            with pytest.raises(ValueError):
                active_rule(*inputs)
