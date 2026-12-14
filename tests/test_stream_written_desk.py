"""The publication website cannot smuggle text through the picture-only route."""

from types import SimpleNamespace
import orjson
from PIL import Image
import pytest
import torch

from test_stream_written_page import Sensor, tiny, action, dec, page, pen
from radial import stream_written_desk as web, stream_canvas_desk as photo
from radial.stream_folio import Glyph, Folio, png
from research.stream_mixed_material import language


@pytest.fixture(scope="module")
def kit():
    torch.manual_seed(8199)
    _, joint = language()
    app = web.Notebook(joint)
    net = tiny().eval()
    net.choose.weight.data.zero_()
    net.choose.bias.data.zero_()
    net.choose.bias.data[pen.DRAW] = 40
    app.pen = page.Writer(Sensor().eval(), net, dict(selected=dict(weights="unit")))
    app.reader = page.visual.Interpreter(page.visual.Names().eval())
    q = joint.alphabet.spelling.render("墨".encode())
    img = Glyph.from_image(Image.new("RGBA", (13, 23), (5, 17, 23, 117)))
    p = photo.package(Folio((img,)))["frames"]
    return app, dict(
        question=photo.package(q)["frames"],
        passage=p,
        illustrated=False,
        library="off",
        prefix=dict(png=[], events=[]),
        limit=6,
    )


def run(app, cmd, **kw):
    data = app.request(dict(op="written", step=cmd, **kw))
    return orjson.loads(orjson.dumps(data))


def test_opaque_resume_cli_parity(kit, monkeypatch):
    app, query = kit

    def forbidden(*args, **kwargs):
        raise AssertionError("No post hoc name may be needed")

    monkeypatch.setattr(app.reader, "read", forbidden)
    monkeypatch.setattr(web.hand, "interpret", forbidden)
    out = run(app, "write", **query)
    assert out["events"] == ["stamp"] * 6 and out["end"] == "limit" and "text" not in out
    pngs = out["page"]["cells"]
    prefix = dict(png=pngs[:3], events=out["events"][:3])
    y = run(app, "write", **dict(query, prefix=prefix, limit=3))
    assert out["page"] == y["page"] and y["prior"] == 3
    prefix["png"][-1] = photo.data(png(Image.new("RGBA", (16, 16), "white")))
    z = run(app, "write", **dict(query, prefix=prefix, limit=3))
    assert z["page"]["cells"][:3] == prefix["png"] and z["page"]["surface"] != y["page"]["surface"]


def test_unreadable_keeps_bytes(kit):
    app, q = kit
    x = run(app, "write", **q)
    cells = photo.receive(q["passage"])
    store = dict(
        png=[photo.data(png(cells.cells[0].original())), x["page"]["cells"][0]], events=[1, "stamp"]
    )
    b = run(app, "read", answer=store, minimum=1.0)
    assert b["names"][0] is None and b["text"] == "\ufffc" * 2
    assert b["routes"] == ["original", "interpreted"]
    assert b["surface"] == b["projection"]["surface"] and b["projection"]["images"] == [0, 1]
    for code in ("html", "eqg"):
        result = run(app, "export", answer=store, format=code)
        assert result["surface"] == b["surface"] and result["events"]["events"] == store["events"]
        saved = web.app.stream(photo.raw(result[code]), app.joint)
        assert saved.fingerprint == b["surface"]


@pytest.mark.parametrize(
    "name,bad",
    [
        ("prefix", dict(png=[], events=[], text="X")),
        ("limit", True),
        ("limit", 0),
        ("library", "room"),
        ("illustrated", 1),
        ("verbatim", "X"),
    ],
)
def test_packet_contract(kit, name, bad):
    app, q = kit
    with pytest.raises(ValueError):
        run(app, "write", **{**q, name: bad})


def test_no_text_based_shelf_guess(kit, monkeypatch):
    app, q = kit

    def broken(**kw):
        raise AssertionError("No title predicted")

    monkeypatch.setattr(web.app, "library", broken)
    data = run(app, "write", **dict(q, passage=None, library="fit"))
    assert data["visit"]["status"] == "no_request"


def test_lookup_call_uses_predicted_fields(kit, monkeypatch):
    app, q = kit
    q = dict(q, passage=None, library="fit", illustrated=True)
    user = photo.receive(q["question"])
    prompt = page.Page.query(user)
    lookup = page.Answer.render(
        prompt,
        dec.Emission(
            (
                action(pen.FIND),
                action(pen.LIFT, 2, 2),
                action(pen.BREAK),
                action(pen.LIFT, 2, 2),
                action(pen.HALT),
            ),
            "eos",
        ),
    )

    def verify(*args):
        assert args == ("墨", "墨")
        return None

    monkeypatch.setattr(app.pen, "write", lambda *a, **k: lookup)
    monkeypatch.setattr(
        web.app,
        "library",
        lambda **kw: SimpleNamespace(close=lambda: None, lookup=verify, identity="test"),
    )
    data = run(app, "write", **q)
    assert data["visit"]["status"] == "absent" and data["visit"]["fields"] == ["墨", "墨"]
