"""Inject a visual-field perturbation into a synthetic next-picture distribution."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from radial.stream_actions import Alphabet, Spellings
from radial.stream_atlas import StrokeEncoder, Reader
from radial.stream_codec import StreamCodec, V, END
from radial.stream_exchange import loads
from radial.stream_folio import Glyph, Folio
from radial.stream_interleaved import Adapter
from radial.stream_language import LanguageConfig, StreamLM
from radial.stream_local_words import prepare
from radial.stream_mixed_writer import Offset, Writer, checked_weights, plate_source, Replay
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from research.stream_legend import ASSETS


@pytest.fixture(scope="module")
def writer():
    torch.manual_seed(41)
    cfg = LanguageConfig(width=24, heads=3, kv=1, hidden=40, depth=4, context=160)
    base = StreamLM(cfg).eval().requires_grad_(False)
    eye = Reader(StrokeEncoder("small").eval())
    a = Adapter(cfg, eye.model.output).eval().requires_grad_(False)
    # Degenerate fixture with a uniform occurrence law. Do not load any trained model.
    a.eyes.query.weight.zero_()
    a.eyes.gate.weight.zero_()
    a.eyes.gate.bias.fill_(3.0)
    codec = StreamCodec.load(ASSETS / "bytes.json")
    joint = Joint(Alphabet.native(Spellings(Tiles.load()), codec))
    return Writer(joint, base, a, eye)


def mark(n):
    v = Image.new("RGBA", (12, 10), (155, 155, 160, 234))
    v.putpixel((n, 4), (0, 1, 0, 239))
    return Glyph.from_image(v, text="A", suggested="B")


def test_feedback_and_physical_change(writer, tmp_path):
    a, b = mark(2), mark(3)
    value = Folio((a, b, a))
    normal = writer(value, "Choose one.", limit=3)
    assert normal.result.addresses == (0, 0, 0)
    seen = []
    moved = writer(
        writer.joint.encode(value),
        "Choose one.",
        limit=3,
        edit=Offset(1, 5, step=0),
        notify=lambda s, g: seen.append((s.action, g.rgba)),
    )
    assert moved.result.addresses == (1, 0, 0) and moved.result.stop == "cap"
    assert seen == [(V + 1, b.rgba), (V, a.rgba), (V, a.rgba)]
    assert moved.steps[0].conditional[1] > 0.98
    assert abs(moved.steps[0].probability_image - normal.steps[0].probability_image) < 1e-7
    assert moved.steps[1].field == normal.steps[1].field
    assert all(x.text is None for x in moved.visual.cells)
    dest = tmp_path / "images"
    moved.write(dest, writer.joint)
    check = json.loads((dest / "trace.json").read_bytes())
    for path, digest in check["files"].items():
        assert hashlib.sha256((dest / path).read_bytes()).hexdigest() == digest
    stream = loads((dest / "answer.eqg").read_bytes(), writer.joint)
    assert writer.joint.read(stream).cells.fingerprint == moved.visual.fingerprint
    with Image.open(dest / "drawing-000.png") as im:
        assert im.tobytes() == b.rgba
    assert writer(stream, limit=1).visual.cells[0].rgba == a.rgba


def test_interleaving_and_clamps(writer):
    joint = writer.joint
    strokes = Folio((mark(1), mark(4)))
    src = SimpleNamespace(folio=strokes, group=(1, 0), labels=("a", "b"), verify=lambda: None)
    page = plate_source(src, joint.alphabet.spelling)
    e = prepare(joint, page, "a and b?")
    assert page.project() == "b：\ufffc\na：\ufffc"
    assert e.images.cells[0].rgba == mark(4).rgba
    assert writer(page, "a and b?", limit=2, hide=True).projection == "\ufffc\ufffc"
    with pytest.raises(ValueError):
        writer(page, limit=200)
    with pytest.raises(ValueError):
        writer(page, limit=1, edit=Offset(2, 0))
    with pytest.raises(ValueError):
        Offset(0, float("nan"))
    with pytest.raises(ValueError):
        writer("Unbound [G1] text.", limit=1)


def test_text_roles_and_wrong_base(writer, tmp_path):
    check = Replay(writer.joint, Folio((mark(5),)))
    for k in (0, END):
        check.state = [SimpleNamespace(action=k)]
        assert check.echo(0, torch.tensor([k]), torch.tensor([False])).item() == k
    base = writer.decoder.net
    path = tmp_path / "base.safetensors"
    save_file(base.state_dict(), str(path))
    tag = hashlib.sha256(path.read_bytes()).hexdigest()
    checked_weights(base, path, tag)
    with pytest.raises(ValueError):
        checked_weights(base, path, "00" * 32)
    with pytest.raises(ValueError):
        checked_weights(StreamLM(base.cfg), path, tag)
