from types import SimpleNamespace
import pytest
import numpy as np
from research.visible_subject import study as s, assess, recount, audit
from equisymbol.visual_dialogue import catalogue_law


def fixture(n):
    for i in range(n):
        for lang in ("en", "zh"):
            for rev in (True, False):
                for present in (True, False):
                    group = {}
                    for mode in s.PROBES:
                        named = (
                            mode == "joint"
                            or mode == "previous"
                            and i % 3
                            or mode == "point"
                            and rev
                        )
                        hit = bool(named)
                        show = bool(present or mode == "closed")
                        complete = bool(present and named and (lang == "zh" or i % 5))
                        group[mode] = dict(
                            name=hit,
                            complete=complete,
                            direction=bool(i % 5),
                            opening=show,
                            illustrated=show,
                            wrong_page=show and not hit,
                            named_decline=not present and hit,
                            decline=not show and not hit,
                            status="opened" if show else "missing",
                            route=mode,
                            withdrawal=("withdrawn" if hit else "retained")
                            if present and mode != "closed"
                            else None,
                        )
                    yield dict(
                        ordinal=i,
                        form=i % 16,
                        language=lang,
                        reverse=rev,
                        serif=rev,
                        present=present,
                        grades=group,
                    )


def test_joint_pairs():
    rows = list(fixture(32))
    samples, measured = assess.summarize(rows, 300)
    assert measured["recommendation"] and len(samples) == 32
    assert measured["strata"]["missing"]["all"]["arms"]["closed"]["illustrated"] == 128
    assert measured["paired"]["arms"]["joint"]["perfect"]["rate"] == 25 / 32
    assert measured["paired"]["arms"]["joint"]["present_answers"]["rate"] == 114 / 128
    table = np.array(
        [[[x["values"][m][v] for v in assess.KEYS] for m in s.PROBES] for x in samples]
    )
    for key, group in (("paired", "ordinal"), ("wording", "form")):
        assert (
            recount.intervals(table, measured[key], [x[group] for x in samples], 300)
            == 80
        )
    rows[0]["grades"]["joint"]["withdrawal"] = "substituted"
    assert not assess.summarize(rows, 60)[1]["recommendation"]
    with pytest.raises(AssertionError):
        assess.summarize(rows[:-1], 60)


def test_emit_name_recover():
    names = ("A", "B", "AB")
    decoder = catalogue_law.Inventory(names, (b"A", b"B", b"AB"), (3, 4))
    fired = {}

    def observe(h):
        fired[h] = np.array([1, 2, 4, 0, 0] if not h else [0, 1, 0, 3, 2], np.float32)
        return fired[h]

    d = decoder.decide(observe)
    assert d.certified and audit.decision(d.record()) == d
    audit.HeapReader(decoder).verify(d.record(), fired)


def test_withdraw_before_return():
    def refuse(_):
        raise AssertionError("Withdrawn page cannot reach the underlying book")

    x = SimpleNamespace(lookup=refuse)
    assert assess.remove(x, "水", dict(name="水", status="opened")) == "withdrawn"
    assert assess.remove(x, "日", dict(name=None, status="unreadable")) == "none"
