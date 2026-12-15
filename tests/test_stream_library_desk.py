"""Exercise the local interface without opening the private dictionary."""

from base64 import b64decode
from PIL import Image
import pytest
import orjson

from equisymbol.pipeline import Pipeline
from radial.ilm.tokens import vocabulary
from radial.stream_ink_sheet import unpack
from radial.stream_library_desk import Workbench, encode, png, stage, part


def request(bench, parts, **kw):
    raw = bench.request(dict(method="prepare", question=dict(parts=parts, **kw)))
    packed = orjson.dumps(raw, option=orjson.OPT_SERIALIZE_NUMPY)
    return orjson.loads(packed)["question"]


def test_mix_and_export():
    b = Workbench(Pipeline())
    raster = Image.new("RGB", (17, 9), (64, 97, 240))
    code = vocabulary().encode("山")
    items = [{"tokens": code}, {"mark": encode(png(raster))}, {"text": "A"}]
    q = request(b, items)
    assert q["letters"] == ["山", None, "A"] and q["tokens"] is None
    packed = q["working"]
    raw = unpack(b64decode(packed["file"]))
    assert len(raw) == 3 and raw.cells[1].rgba == raster.convert("RGBA").tobytes()
    uploaded = request(b, [dict(ink=packed["file"])])
    assert uploaded == q
    s = request(b, items, **{"from": packed["fingerprint"], "edits": [dict(at=1, put=dict(text="b"))]})
    assert s["original"] == packed and s["changed"] == [1] and s["sites"][1]["edited"]
    assert s["letters"] == ["山", "b", "A"]
    assert vocabulary().decode(s["tokens"]) == "山bA"
    with pytest.raises(ValueError):
        request(b, items, edits=[dict(at=1, put=dict(text="wrong"))])
    with pytest.raises(ValueError):
        request(b, items, **{"from": s["working"]["fingerprint"], "edits": [dict(at=0, put="original")]})
    out = b.request(dict(method="prepare", question=dict(parts=items), anonymous=True))
    assert "letters" not in out["question"] and "tokens" not in out["question"]


@pytest.mark.parametrize(
    "x",
    [
        {"file": "/tmp/whatever"},
        {"url": "example"},
        {"tokens": [-1]},
        {"text": "x", "ink": "a"},
        {"text": ""},
        {"image": "bad+"},
        {"mark": "?"},
        {"ink": "SGVsbG8="},
    ],
)
def test_no_local_or_external_requested_files(x):
    with pytest.raises((ValueError, OSError)):
        part(x)


def test_bad_stage_or_method():
    p = Pipeline()
    with pytest.raises(ValueError):
        stage(p, dict(parts=[]))
    b = Workbench(p)
    for mode in ("read", "predict", "unknown"):
        with pytest.raises(ValueError):
            b.request(dict(method=mode, question=dict(parts=[dict(text="query")])))
    with pytest.raises(ValueError):
        b.request(dict(method="prepare", question=dict(parts=[dict(text="query")]), limit=True))


def test_supplemental_page_marks_are_physical_crops():
    from hashlib import sha256
    from radial.ilm.language import Glyph, Tape, Folio
    from radial.stream_scroll_input import Document
    from equisymbol.vision import VisualInput
    from equisymbol.lines import Reading, Decision

    class Eye:
        def read(self, view, match):
            assert match
            box = (2, 1, 5, 9)
            actual = Glyph.from_image(view.crop(box))
            v = Folio((actual,))
            idx = dict(
                kind="image",
                mode="lines",
                boxes=[box],
                start=0,
                stop=1,
                original=0,
                origins=[0],
                size=view.size,
                source=sha256(view.tobytes()).hexdigest(),
                visual=v.fingerprint,
            )
            obs = Tape(Document((actual,), (idx,), (None,)))
            d = Decision(0, 3.5, 3, 1, 0, (1,) * 8, None, 0.0, None, True)
            return Reading(obs, (d,), ())

    im = Image.new("RGB", (19, 11), (4, 37, 73))
    b = Workbench(Pipeline(layer=VisualInput(reader=Eye())))
    q = request(b, [dict(text="ab"), dict(image=encode(png(im)))])
    assert q["pages"][0]["boxes"] == [[2, 2, 1, 5, 9]]
    assert q["sites"][2]["uncertain"] and not q["sites"][2]["matched"]
