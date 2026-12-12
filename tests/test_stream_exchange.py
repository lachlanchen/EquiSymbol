from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest
from PIL import Image

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_exchange import dumps, loads, HEADER, BLOCK
from radial.stream_folio import Folio, Glyph
from radial.stream_illustrator import Illustration
from radial.stream_raster import Tiles
from radial.stream_tape import Joint


@pytest.fixture(scope="module")
def joint():
    root = Path(__file__).resolve().parents[1]
    codec = StreamCodec.load(root / "models/glyph-stream/bytes.json")
    return Joint(Alphabet.native(Spellings(Tiles.load()), codec))


def mixed(joint):
    c = Glyph.from_image(
        Image.fromarray(np.random.default_rng(21).integers(0, 256, size=(31, 55, 4), dtype="u1")),
        text="x",
    )
    typed = joint.alphabet.spelling.render("A𒀭\ufffc保e\u0301".encode())
    return Folio((c, *typed.cells, c))


def test_pictures_visible_and_repeated(joint, tmp_path):
    cells = mixed(joint)
    tape = joint.encode(cells)
    data = dumps(tape)
    assert tape == loads(data, joint)
    out = joint.read(tape)
    assert out.cells.strip_labels() == cells.strip_labels()
    assert out.cells.project() == "\ufffcA𒀭\ufffc保e\u0301\ufffc"
    assert len(tape.bank) == 1 and out.objects == ((0, 0), (7, 0))
    # A flipped bit in an explicit factor remains recoverable.
    changed = bytearray(data)
    changed[HEADER.size] ^= 1
    decoded = joint.read(loads(bytes(changed), joint))
    assert decoded.cells == out.cells and decoded.errors[0][0] == 1


def test_persist_empty(tmp_path, joint):
    empty = Folio(())
    r = Illustration(mixed(joint), None, "full", None, empty, joint.encode(empty), "no_column")
    d = tmp_path / "response"
    r.write(d)
    assert json.loads((d / "answer.json").read_text())["status"] == "no_column"
    assert loads((d / "answer.eqg").read_bytes(), joint) == r.tape
    assert not (d / "answer.png").exists()
    with pytest.raises(FileExistsError):
        r.write(d)


@pytest.mark.parametrize("field", [0, 8, 52, 75, -1])
def test_malformed(joint, field):
    b = bytearray(dumps(joint.encode(mixed(joint))))
    b[field] ^= 7
    with pytest.raises(ValueError):
        loads(bytes(b), joint)


def test_truncated_excessive_and_wrong_vocabulary(joint):
    tape = joint.encode(mixed(joint))
    b = dumps(tape)
    i = HEADER.size + len(tape.words)
    w, h, n = BLOCK.unpack_from(b, i)
    for s in (b[:3], b[:-1], b + b"x", b[:i] + BLOCK.pack(1, 1, n) + b[i + BLOCK.size :], b[: i + 3]):
        with pytest.raises(ValueError):
            loads(s, joint)
    with pytest.raises(ValueError):
        loads(b, joint, pixels=w * h + 1)
    with pytest.raises(ValueError):
        dumps(replace(tape, bank_hash="f" * 64))
    with pytest.raises(ValueError):
        loads(dumps(replace(tape, vocab="c" * 64)), joint)


def test_one_large_and_repeated_noise(joint):
    g = Glyph(1, 1, b"\x01\x02\x03\x04")
    x = joint.encode(Folio((g,) * 42))
    assert loads(dumps(x), joint, pixels=42) == x
    with pytest.raises(ValueError):
        loads(dumps(x), joint, pixels=41)
