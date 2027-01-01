import base64
import json
import zlib

from PIL import Image
import pytest

from tools.read_glyphs import Layer, Reading, Reader, prepare


def test_shapes_and_token_inputs(tmp_path):
    blob = bytes([23, 85, 9, 255]) * 4
    img = Image.frombytes("RGBA", (2, 2), blob)
    arg = prepare(img)
    assert zlib.decompress(base64.b64decode(arg["z"])) == blob
    assert prepare([0, 19]) == dict(kind="tokens", ids=[0, 19])
    assert prepare("十二")["kind"] == "text"
    with pytest.raises(ValueError):
        prepare([True])
    with pytest.raises(ValueError):
        prepare([-3])
    assert prepare(b"eqread01")["kind"] == "eqr"
    with pytest.raises(RuntimeError):
        Reader().read("closed")
    f = tmp_path / "x.json"
    f.write_text("[0,1,2]")
    assert prepare(f)["ids"] == [0, 1, 2]
    f.write_text('{"x": "no"}')
    with pytest.raises(ValueError):
        prepare(f)


def test_contact_sheet_and_write_once(tmp_path):
    blob = bytes([125, 18, 72, 0, 4, 5, 6, 255])
    x = dict(
        width=2,
        height=1,
        positions=[[0, 0], [1, 0]],
        tiles=[[1, 1], [1, 1]],
        eqg="MA==",
        z=base64.b64encode(zlib.compress(blob)),
        ids=[5, 7],
    )
    layer = Layer.load(x)
    rec = Reading("x", b"abc", layer, layer, dict(info=2))
    target = tmp_path / "result"
    rec.save(target)
    assert Image.open(target / "original.png").tobytes() == blob
    assert json.loads((target / "ids.json").read_text()) == [5, 7]
    assert (target / "reading.eqr").read_bytes() == b"abc"
    with pytest.raises(FileExistsError):
        rec.save(target)
    with pytest.raises(ValueError):
        Layer.load({**x, "positions": [[0, 0]]})
