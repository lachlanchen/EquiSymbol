"""One HTTP envelope across the four accepted kinds of page."""

from types import SimpleNamespace
import json
import pytest

import ilm_client
from equisymbol.document_eye import room
from radial.ilm.tokens import vocabulary
from test_visible_cut import fixture


def reader(enabled=True):
    return room.Workspace(
        SimpleNamespace(writer=None, about={}),
        highlighter=fixture() if enabled else None,
    )


def ask(ws, x):
    return ws.fresh("谁？", mode="highlight", page=x)


def test_issue_input_modes_and_lifetime():
    ws = reader()
    assert ws.features()["highlight"]
    ws.ticket = "other"
    p = "黄河水"
    body = ask(ws, p)
    out = ilm_client._checked(body)
    assert body["continuation"] is None and ws.ticket is None
    assert out.text == "河" and out.stop == "interval"
    v = ilm_client._checked(ask(ws, list(vocabulary().encode(p))))
    f = ilm_client._checked(ask(ws, out.files["source.eqg"]))
    assert out.files == v.files == f.files
    assert f.text is None and f.summary()["range"] == (1, 2)
    assert out.complete and out.picture and f.glyphs


@pytest.mark.parametrize(
    "key,x",
    [
        ("marks", 2),
        ("length", 2),
        ("boxes", []),
        ("copy", "河水"),
        ("complete", False),
        ("stop", "eos"),
        ("mode", "navigate"),
    ],
)
def test_refuse_wrong_interval_and_wire_kind(key, x):
    z = json.loads(json.dumps(ask(reader(), "黄河水")))
    z["record"][key] = x
    with pytest.raises((ilm_client.ReadingError, KeyError)):
        ilm_client._checked(z)


def test_no_silent_fallback():
    with pytest.raises(ValueError):
        ask(reader(False), "河水")
    with pytest.raises(ValueError):
        ask(reader(), None)
    with pytest.raises(ValueError):
        reader().fresh(
            "谁？", page="河水", mode="highlight", selection={"book": "history"}
        )
    for args in (["--highlight"], ["--workspace"], ["--workspace", "--cpu"]):
        assert room.options(args).highlight
    assert not room.options(["--cpu"]).highlight
