from pathlib import Path
from io import BytesIO
import json
import pytest
from PIL import Image
from equisymbol import exchange_ink as app
from equisymbol.sign_register import unpack
from radial.ilm.tokens import vocabulary


def test_files_and_refusal(tmp_path):
    source = tmp_path / "typed.txt"
    source.write_text("aBcd \u6728")
    target = source.with_suffix(".eqw")
    app.main([str(source), "--out", str(target)])
    stream = unpack(target.read_bytes())
    assert len(stream.folio) == 6
    assert stream.unknown == (5,)
    with pytest.raises(SystemExit):
        app.main([str(source), "--out", str(target)])
    for ext in ("eqg", "png"):
        dest = tmp_path / f"original.{ext}"
        app.main([str(target), "--out", str(dest)])
        assert app.field(dest)[0] == stream.folio


def test_typed_pieces(tmp_path):
    s = "Test case"
    v = tmp_path / "test.json"
    v.write_text(json.dumps(list(vocabulary().encode(s))))
    a = tmp_path / "test.txt"
    a.write_text(s)
    assert app.field(v)[0] == app.field(a)[0]


def test_unknown_colour_and_transparency(tmp_path):
    img = Image.new("RGBA", (5, 3), (14, 27, 69, 41))
    src = Path(tmp_path) / "source.png"
    img.save(src)
    target = src.with_suffix(".eqw")
    app.main(["--drawing", str(src), "--out", str(target)])
    c = unpack(target.read_bytes())
    assert c.folio.cells[0].rgba == Image.open(BytesIO(src.read_bytes())).tobytes()
    assert c.unknown == (0,)
    with pytest.raises(ValueError):
        app.field(src)
