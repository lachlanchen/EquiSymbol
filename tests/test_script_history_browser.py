from types import SimpleNamespace as Box
from hashlib import sha256
import json

import pytest
from equisymbol import history_reader as h
from research.script_history import browser as b


def test_identity(tmp_path):
    root = tmp_path / "script-history"
    root.mkdir()
    lib = root.parent / "visual-library"
    lib.mkdir()

    def save(where, value):
        content = json.dumps(value).encode()
        where.write_bytes(content)
        return sha256(content).hexdigest()

    parent = save(
        lib / "fit.json",
        dict(
            terminal="a",
            weights="start",
            gpu=dict(base=dict(sha256="2B"), revision="rev"),
        ),
    )
    trained = save(
        root / "remove.json",
        dict(
            parent=parent,
            arm="remove",
            parameters=6225920,
            order=dict(steps=1024),
            initial="a",
            terminal="b",
            weights="hist",
            weight_bytes=12,
        ),
    )
    freeze = save(
        root / "freeze.json", dict(inputs=["sources", parent, "complete", trained])
    )
    rep = save(root / "result.json", dict(freeze=freeze, decision=dict(passed=False)))
    ed = h.Edition.read(rep, trained, root)
    assert not ed.research and ed.parent == "start" and ed.weights == "hist"
    with pytest.raises(ValueError):
        h.Edition.read(rep, parent, root)
    (root / "remove.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        h.Edition.read(rep, trained, root)


def test_update_choice(monkeypatch):
    reader = Box(
        model=Box(),
        book=object(),
        update="old",
        writer="inline",
        consult=lambda q, **kw: ("mixed", kw["mixed"]),
        about={"extra_parameters": 10},
    )
    handler = h.History(reader, "new", Box(weights="hist", research=False))
    assert handler.history.model is reader.model and handler.history.book is reader.book
    assert (
        handler.history.update == "new"
        and handler.update == "old"
        and handler.writer == "inline"
    )
    monkeypatch.setattr(
        handler.history, "consult", lambda q, **kw: ("marks", kw["mixed"])
    )
    assert handler.consult("ask") == ("marks", False)
    assert handler.consult("ask", mixed=True) == ("mixed", True)
    assert (
        handler.about["extra_parameters"] == 6225930 and "history" not in reader.about
    )


def test_miss_and_degenerate():
    empty = b.score(
        dict(route="quote", error=False, title="山", reverse=False), {}, [], None
    )
    wrong = b.score(
        dict(route="write", error=False, title="山", reverse=True),
        {"answer": {"stop": "stop"}},
        [("seal", None)],
        None,
    )
    assert not (
        empty["exact"] or wrong["exact"] or empty["covered"] or wrong["covered"]
    )
    assert isinstance(b.request("水", False), str)
    assert b.request("水", True)[:2] == b"\xff\xd8"
    assert b.request("水", True) != b.request("山", True)


def test_both_required():
    rows = [
        dict(
            title=h,
            reverse=r,
            seen=True,
            route="quote",
            covered=True,
            exact=not (i == 4 and r),
        )
        for r in [True, False]
        for i, h in enumerate(b.TITLES)
    ]
    assert b.summarize(rows)["both"] == 11
    assert b.summarize(rows)["correct"] == 23
    with pytest.raises(AssertionError):
        b.summarize(rows[:-1])
