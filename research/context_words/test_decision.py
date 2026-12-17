"""The matched prediction comparison, nomination and preservation have separate outcomes."""

from . import stats


def example():
    deltas = {
        a + "/" + b: {
            "print-both": dict(interval=[0.001, 0.01]),
            "print": dict(value=0.01),
            "print-spelling": dict(value=-0.01),
        }
        for a, b in stats.COMPETITIONS
    }
    views = {
        a: {v: dict(reading=dict(interval=[0.01, 0.025])) for v in stats.r.VIEWS} for a in stats.ARMS
    }
    row = dict(continuations=deltas, views=views)
    records = {
        a: dict(reference=dict(hidden=dict(retained=True), visible=dict(retained=True)))
        for a in stats.ARMS
    }
    return dict(macro=row, collections={"a": row}), dict(models=records)


def test_control_can_block_prediction():
    x, y = example()
    run = stats.decide(x, y)
    assert run["eligible"] and run["nominee"] == "aligned" and run["prediction"]
    x["macro"]["continuations"]["aligned/next"]["print-both"]["interval"][0] = 0
    run = stats.decide(x, y)
    assert run["eligible"] and run["nominee"] == "direct" and not run["prediction"]
    x["macro"]["continuations"]["direct/grouped"]["print-spelling"]["value"] = -0.021
    assert not stats.decide(x, y)["eligible"]


def test_held_drawing_loss_prevents_replacement_without_reselection():
    x, y = example()
    y["models"]["aligned"]["reference"]["hidden"]["retained"] = False
    run = stats.decide(x, y)
    assert run["nominee"] == "aligned" and run["prediction"] and not run["eligible"]
    assert run["next_trial"] == "diagnostic"
    x["macro"]["continuations"]["aligned/direct"]["print"]["value"] = -0.031
    assert stats.decide(x, y)["nominee"] == "direct"
