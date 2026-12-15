import json
from hashlib import sha256
import pytest
import torch
from safetensors.torch import save_file

from radial.ilm.point import Point
from radial.ilm.address import Reader
from radial.ilm.locate import parser, execute
from radial.stream_folio import Folio
from radial.ilm.tokens import vocabulary
from radial.ilm.language import Pieces


def fixture(tmp, learned=False):
    torch.manual_seed(12)
    a = Point(learned)
    with torch.no_grad():
        a.decline.weight.zero_()
        a.decline.bias.copy_(torch.tensor([-100.0, 100.0]))
    path = tmp / "little.safetensors"
    save_file(a.state_dict(), str(path))
    return path, sha256(path.read_bytes()).hexdigest()


def test_actual_return(tmp_path):
    path, pin = fixture(tmp_path)
    with pytest.raises(ValueError):
        Reader.load(path, "0" * 64)
    model = Reader.load(path, pin)
    source = model.page("capsule [19] compartment storage.")
    b = model.keys.stream("capsule")
    y = source.many([b, b.blind(), b.visual, Pieces.native(vocabulary().encode("capsule"))])
    assert all(x.first.verify(source.tape) and x.second.verify(source.tape) for x in y)
    assert len({x.request for x in y}) == 1 and len({x.first.position for x in y}) == 1
    assert all(x.first.answer is not None and x.second.answer is None and not x.present for x in y)
    with pytest.raises(ValueError):
        source.ask("long" * 8)
    with pytest.raises(ValueError):
        y[0].first.answer.copy.apply(model.keys.stream("altered"))


def test_physical_export(tmp_path):
    path, pin = fixture(tmp_path, True)
    out = tmp_path / "out"
    args = parser().parse_args(
        [
            "--source",
            "sun moon stars",
            "--question",
            "moon",
            "--weights",
            str(path),
            "--sha256",
            pin,
            "--output",
            str(out),
        ]
    )
    doc = execute(args)
    assert not (out / "second.png").exists() and doc["second"]["abstained"]
    assert (out / "first.html").is_file() and (out / "first.bin").is_file()
    assert (
        json.loads((out / "reply.json").read_bytes())["first"]["visual"]
        == Folio.read((out / "first.png").read_bytes()).fingerprint
    )
    with pytest.raises(ValueError):
        execute(args)
