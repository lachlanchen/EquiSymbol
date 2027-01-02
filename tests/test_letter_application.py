from io import BytesIO
import subprocess

from PIL import Image
import pytest

from equisymbol.letter_parts import marks, port, server
from equisymbol.paired_stream import PairedStrip
from equisymbol.pictured_reading import server as previous
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Folio, Glyph


@pytest.fixture(scope="module")
def reader():
    return port.Port(None, "test", "fixture")


def test_direct(reader, tmp_path):
    source = "Bến xe ở München."
    ids = vocabulary().encode(source)
    from_ink = reader.field(source)
    assert from_ink.packet == reader.field(ids).packet
    result = reader.read(from_ink.packet)
    assert result.text == source
    assert result.proposed.description["ids"] == ids
    assert result.record["anonymous"] == 0
    result.save(tmp_path / "out")
    for k in ("ids.json", "reading.eqg", "reading.eqr"):
        second = reader.read(reader.field(tmp_path / "out" / k).packet)
        assert second.text == source and second.eqr == result.eqr
    with pytest.raises((ValueError, TypeError)):
        reader.field([False, 12])
    with pytest.raises((ValueError, TypeError)):
        reader.field([])
    with pytest.raises(ValueError):
        reader.read(result.eqr[:-2] + b"\0\0")


def test_unknown(reader):
    p = marks.palette().typed("День")
    extra = Glyph.from_image(Image.new("L", (41, 43), 93))
    marks2 = Folio(p.original.cells + (extra,))
    raw = PairedStrip(marks2, marks2).eqr
    result = reader.read(raw)
    assert result.text == "День\ufffc"
    assert result.proposed.description["ids"] is None
    assert result.record["anonymous"] == 1
    assert PairedStrip.loads(result.eqr).reading.cells[-1] == extra
    file = BytesIO()
    Image.new("L", (50, 50), "white").save(file, "PNG")
    with pytest.raises(ValueError):
        reader.field(file.getvalue())


def test_controls():
    code = server.script(previous.script())
    assert code.count(b"function choose() {") == 1
    assert b'layoutChoice.value!=="letters"' in code
    assert code.count(b"letterCamera:") == 2
    subprocess.run(["node", "--check"], input=code, check=True)


def test_cli_handoff():
    from equisymbol.letter_parts import cli

    for args in [
        ["--layout", "letters", "--text", "A", "--reader", "small", "--question", "B"],
        ["--layout", "letters", "--text", "A", "--mode", "translate"],
    ]:
        with pytest.raises(SystemExit) as e:
            cli.main(args)
        assert e.value.code == 2
