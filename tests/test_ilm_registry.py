from hashlib import sha256

from PIL import Image, ImageDraw
import pytest
import torch
from safetensors.torch import load, save

from equisymbol.lines import _packed
from equisymbol import Glyph
from equisymbol.registry import Registry, compile_index
from equisymbol.relations import alphabet
from equisymbol.vision import VisualInput


def stroke(i):
    im = Image.new("L", (20, 20), 255)
    if i:
        ImageDraw.Draw(im).line((1, 7, 18, i), fill=0, width=3)
    return Glyph.from_image(im)


@pytest.fixture
def table(tmp_path):
    a, b, c = stroke(7), stroke(14), stroke(0)
    tape = _packed((a, c, b, b))
    path = tmp_path / "file"
    pin = compile_index(path, tape)
    assert pin == sha256(path.read_bytes()).hexdigest()
    return tape, path, pin


def test_vectors_and_equal_rank(table):
    ref, path, pin = table
    q = Registry(path, pin, reference=ref)
    prev = alphabet(ref)
    assert q.slots == prev.slots == (0, 2, 3)
    assert torch.equal(q._vectors, prev._vectors)
    assert q.align(ref).hits == prev.align(ref).hits
    assert q.align(ref).hits[2].position == 2 and q.align(ref).hits[2].gap == 0
    assert q.vector_bytes == 3 * 64 * 4
    q.encoder.train()
    with pytest.raises(ValueError):
        q.align(ref)


def test_reference_and_bytes(table):
    ref, path, pin = table
    with pytest.raises(FileExistsError):
        compile_index(path, ref)
    with pytest.raises(ValueError, match="digest"):
        Registry(path, "", reference=ref)
    with pytest.raises(ValueError, match="alphabet"):
        Registry(path, pin, reference=_packed(tuple(reversed(ref.cells))))
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(ValueError, match="Unverified"):
        Registry(path, pin, reference=ref)
    with pytest.raises(ValueError):
        VisualInput(index=(path, pin), match=False)


@pytest.mark.parametrize(
    "problem", ("alias", "overflow", "zero", "reversed", "nonfinite", "key", "encoder", "precision")
)
def test_malformed(table, problem):
    ref, path, _ = table
    data = load(path.read_bytes())
    if problem == "alias":
        data["slots"][1] = 0
    if problem == "overflow":
        data["slots"][-1] = len(ref)
    if problem == "zero":
        data["vectors"][0] = 0
    if problem == "reversed":
        data["slots"] = data["slots"].flip(0)
    if problem == "nonfinite":
        data["vectors"][1, 53] = torch.nan
    if problem == "key":
        data.pop("encoder")
    if problem == "encoder":
        data["encoder"][5] ^= 255
    if problem == "precision":
        data["vectors"] = data["vectors"].half()
    path.write_bytes(save(data))
    with pytest.raises(ValueError):
        Registry(path, sha256(path.read_bytes()).hexdigest(), reference=ref)
