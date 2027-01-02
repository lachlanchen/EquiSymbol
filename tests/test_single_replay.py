from copy import deepcopy
from types import SimpleNamespace as Box
import os

import pytest

from research.single_writer.compare import batch, compare, totals, measured
from research.single_writer.observe import restore_opens
from research.single_writer.trial import State
from research.single_writer.examples import replace


def test_alias_is_seen(tmp_path):
    current = tmp_path / "common"
    control = tmp_path / "reader"
    current.write_bytes(b"ok")
    control.write_bytes(b"old")
    link = tmp_path / "link"
    link.hardlink_to(control)
    with restore_opens(tmp_path, "common", ["reader"]) as observed:
        assert current.read_bytes() == b"ok"
    assert set(observed) == {"common"}
    with pytest.raises(RuntimeError, match="Restore isolation"):
        with restore_opens(tmp_path, "common", ["reader"]):
            current.read_bytes()
            os.close(os.open(link, os.O_RDONLY))
    with pytest.raises(RuntimeError, match="Restore isolation"):
        with restore_opens(tmp_path, "common", ["reader"]):
            pass


def test_each_call_checks_state_including_errors():
    class App:
        def __init__(self):
            self.net = Box(deltas=lambda: [Box(enabled=True)], fingerprint="first")

        def submit(self, p, m, q=None):
            if p == "bad":
                self.net.fingerprint = "second"
                raise ValueError("invalid request after update")
            return p

    model = State(App(), "first", lambda n: n.fingerprint)
    assert model.submit("sample", "answer") == "sample"
    with pytest.raises(AssertionError):
        model.submit("bad", "translate")


def test_error_attribution():
    a = batch(
        "answer",
        dict(
            stop="eos",
            packet="R",
            quote="Q",
            decisions=[dict(action=9, probability=0.5)],
        ),
        "P",
        "q",
    )
    b = deepcopy(a)
    b["path"] = [(9, 0.7)]
    result = compare(a, b)
    assert result["same"] and result["maximum_mass_error"] == pytest.approx(0.2)
    b["quote"] = "new"
    changed = compare(a, b)
    assert changed["observed"] and changed["changed_given_same"] and not changed["same"]
    b["source"] = "second"
    different = compare(a, b)
    assert (
        not different["changed_given_same"] and different["maximum_mass_error"] is None
    )
    tab = totals([None, result, changed, different])
    assert tab["counts"]["same"] == 1 and tab["counts"]["missing"] == 1
    assert tab["counts"]["probabilities_different"] == 2 and tab[
        "max_abs"
    ] == pytest.approx(0.2)


def test_translation_stop_probability():
    v = Box(
        reply=None,
        source=None,
        question=None,
        report={
            "operation": "translate",
            "translation": dict(
                runs=[dict(proposed=3, choices=[dict(mass=0.2)])],
                parts=[
                    dict(
                        stop="eos",
                        end_action=dict(proposed=0, choices=[dict(mass=0.8)]),
                    )
                ],
            ),
        },
    )
    r = measured(v)
    assert r["stop"] == ["eos"] and r["path"] == [(3, 0.2), (0, 0.8)]
    other = batch(
        "translate",
        dict(stop="eos", packet=None, trace=[[3, 3, 0.2, 0.8, 3], [0, 0, 0.8, 0.8, 0]]),
        None,
    )
    assert compare(r, other)["complete_path"] and compare(r, other)["same"]


def test_anonymous_single_edit():
    from equisymbol.studio_ink.typeset import literal

    source = literal("30").eqr
    assert replace(source, 1, literal("1").eqr) == literal("31").eqr
    with pytest.raises(ValueError):
        replace(source, 2, literal("1").eqr)
    with pytest.raises(ValueError):
        replace(source, 1, literal("11").eqr)
