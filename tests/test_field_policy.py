import json

import pytest

from equisymbol.document_eye import field_policy as rules


class Base:
    editions = {}
    release = "reader"
    choice = dict(entry={"ayto": True, "jin-root": True, "jin-affix": False}, date=True)

    def details(self):
        return [
            dict(id="ayto", tasks=["entry", "date"]),
            dict(id="jin-root", tasks=["entry"]),
        ]

    def __call__(self, q, **kw):
        return rules.runtime.Envelope(dict(mode=kw["task"], payload=q), {})


def test_gate_is_per_book_and_task(monkeypatch):
    decision = {"ayto": dict(entry=True, date=False), "jin-root": dict(entry=False)}
    monkeypatch.setattr(rules, "verify", lambda a, b: decision)
    monkeypatch.setattr(
        rules.field_accept,
        "answer",
        lambda desk, q, e, t, method: rules.runtime.Envelope(
            dict(mode=t, payload=q, search=method), {}
        ),
    )
    book = rules.Desk(Base(), "verified")
    assert [k["unique"] for k in book.details()] == [["entry"], []]
    q = object()
    a = book(q, edition="ayto", task="entry")
    assert (
        not a.record["suggestion"]
        and a.record["search"] == "unique"
        and a.record["payload"] is q
    )
    for k, t in (("ayto", "date"), ("jin-root", "entry")):
        empty = book(q, edition=k, task=t)
        assert empty.record["status"] == "suggestions_only" and not empty.files
        choice = book(q, edition=k, task=t, suggest=True)
        assert choice.record["suggestion"] and choice.record["payload"] is q
        assert choice.record["search"] == "agreement"
    for k, t, s in (
        ("jin-root", "date", True),
        ("jin-affix", "entry", True),
        ("ayto", "entry", 1),
        ("ayto", "entry", "false"),
    ):
        with pytest.raises(ValueError):
            book(q, edition=k, task=t, suggest=s)


def test_reject_unrelated_editor_or_output(tmp_path):
    def stage(k, **kw):
        data = json.dumps(
            dict(
                stage=k,
                bindings={"evidence/stream-v1/open-fields/protocol.md": rules.PROTOCOL},
                **kw,
            )
        ).encode()
        (tmp_path / (k + ".json")).write_bytes(data)
        return rules.pages.sha(data)

    choice = {k: dict(entry=True) for k in rules.field_station.BOOKS}
    r = stage("responses", sources="source", questions=20, delivered=60, check="parent")
    s = stage(
        "seal", checked=True, sources="source", counts={"decisions": 60}, responses=r
    )
    v = stage("result", decision=choice, seal=s)
    pin = stage(
        "check",
        checked=True,
        decision=choice,
        questions=20,
        decisions=60,
        result=v,
        seal=s,
        sources="source",
    )
    assert rules.verify(pin, "parent", tmp_path) == choice
    with pytest.raises(ValueError):
        rules.verify(pin, "other", tmp_path)
    stage("responses", questions=21)
    with pytest.raises(ValueError):
        rules.verify(pin, "parent", tmp_path)


def test_explicit_opt_in_through_public_api():
    from types import SimpleNamespace as S
    from equisymbol.document_eye import room
    from ilm_client import _checked

    station = rules.Desk(Base(), None)
    net = S(writer=None, about=dict(modes=["extract"]))
    user = room.Workspace(net, fields=station)
    assert all(not v["unique"] for v in user.features()["fields"])
    query = dict(selection={"edition": "ayto"}, mode="date")
    r = _checked(user.fresh("When?", **query))
    assert (
        not r.files and not r.complete and r.summary()["status"] == "suggestions_only"
    )
    for bad in (1, None, "false", []):
        with pytest.raises(ValueError):
            user.fresh(
                "When?", selection=dict(edition="ayto", suggest=bad), mode="date"
            )
