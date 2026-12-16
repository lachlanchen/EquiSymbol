"""Verify visual Studio transport on disposable states, including unencodable pixels."""

from base64 import b64decode
import orjson
import pytest
from PIL import Image, ImageDraw, ImageFont

from radial.ilm.tokens import vocabulary
from radial.stream_visual_desk import VisualWorkbench, _validate
from radial.stream_library_desk import encode, png, unpack

pytest_plugins = ("test_visual_language",)


def field(s=None, **more):
    return dict(parts=[dict(text=s) if s is not None else more])


def send(system, task, **request):
    result = VisualWorkbench(system).request(dict(task=task, op="visual", **request))
    return orjson.loads(orjson.dumps(result, option=orjson.OPT_SERIALIZE_NUMPY))


def tape(view):
    doc = unpack(b64decode(view["file"]))
    assert view["fingerprint"] == doc.fingerprint
    return doc


def test_real_camera_and_edit(system):
    page = Image.new("L", (630, 76), 255)
    ImageDraw.Draw(page).text(
        (9, 14), "This ticket costs 76 dollars.", fill=0, font=ImageFont.truetype("DejaVuSans.ttf", 34)
    )
    original = field(image=encode(png(page)))
    supplied = field("How much?")
    result = send(system, "read", source=original, question=supplied)
    physical = tape(result["source"]["original"] or result["source"]["working"])
    assert len(physical) > 6
    boxes = result["source"]["pages"][0]["boxes"]
    assert all(
        physical.cells[i].original() == page.crop((x, y, u, v)).convert("RGBA")
        for i, x, y, u, v in boxes
    )
    assert boxes
    answer = result["answer"]
    assert all(origin["field"] == "source" for origin in answer["origins"])
    assert tape(answer) == tape(result["source"]["working"]).take(
        c["position"] for c in answer["origins"]
    )
    edit = {**original, "from": physical.fingerprint, "edits": [dict(at=0, put={"text": "水"})]}
    prepared = send(system, "prepare", source=edit)["source"]
    assert tape(prepared["original"]) == physical
    assert tape(prepared["working"]).cells[0] == system.prepare("水").working.visual.cells[0]
    assert len(prepared["reading"]["cells"]) == len(physical)
    edit["from"] = "a" * 64
    with pytest.raises(ValueError):
        send(system, "prepare", source=edit)


def test_lossless_exchange_no_labels(system, monkeypatch):
    image = Image.frombytes("RGBA", (2, 4), bytes(range(32)))
    source = field(mark=encode(png(image)))
    q = "Which mark?"
    one = send(system, "read", source=source, question=field(q))
    assert one["answer"]["letters"] == [None]
    raw = tape(one["answer"])
    assert raw.cells[0].rgba == image.tobytes()

    def forbidden(*args):
        raise AssertionError("Explicit glyph-only operation called the projector")

    monkeypatch.setattr(system, "posterior", forbidden)
    two = send(
        system,
        "read",
        source=field(ink=one["answer"]["file"]),
        question=field(tokens=vocabulary().encode(q)),
        anonymous=True,
    )
    assert two["answer"]["origins"][0]["position"] == 0
    assert tape(two["answer"]) == raw
    assert all(key not in two["answer"] for key in ("letters", "reading", "tokens"))
    assert "letters" not in two["source"]
    assert one["question"]["working"] == two["question"]["working"]
    assert two["model"]["total"] == 20732233


def test_draw_erased_sites(system):
    q = field("fill")
    sites = [2, 0]
    a = send(system, "complete", question=q, source=field("地图河"), sites=sites)
    b = send(system, "complete", question=q, source=field("A图B"), sites=sites, anonymous=True)
    for key in ("filled", "answer"):
        assert tape(a[key]) == tape(b[key])
    assert b["answer"]["sites"] == sites and "reading" not in b["answer"]
    assert len(a["answer"]["reading"]["probability"]) == 2
    assert tape(a["filled"]).take(sites) == tape(a["answer"])
    assert tape(a["filled"]).cells[1] == tape(a["source"]["working"]).cells[1]
    c = send(system, "complete", source=field("ink"), sites=[0])
    assert c["question"] is None and len(tape(c["filled"])) == 3


def test_pen(system):
    one = send(system, "write", question=field("Hello 水"), limit=6)
    two = send(system, "write", question=field("Hello 水"), limit=6, anonymous=True)
    assert one["answer"]["fingerprint"] == two["answer"]["fingerprint"]
    assert two["answer"]["stop"] == one["answer"]["stop"]


@pytest.mark.parametrize(
    "body",
    [
        dict(op="workbench"),
        dict(task="consult"),
        dict(limit=True),
        dict(anonymous=1),
        dict(task="complete", sites=[True]),
        dict(task="complete", sites=[1] * 2),
        dict(task="complete", sites=[-1]),
        dict(task="read", sites=[0]),
        dict(task="read", source=None),
        dict(path="file.png"),
        dict(weights="x"),
    ],
)
def test_reject_before_load(body):
    with pytest.raises(ValueError):
        _validate({**dict(op="visual", question=field("A"), source=field("B"), task="prepare"), **body})
