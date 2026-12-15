from hashlib import sha256
import json
import torch
import pytest
from safetensors.torch import save
from radial.ilm.relation import Relation
from radial.ilm.read_pairs import parser, run
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import unpack


def test_custom(tmp_path):
    model = Relation()
    with torch.no_grad():
        model.decline.weight.zero_()
        model.decline.bias[0] = -120
        model.decline.bias[1] = 120
    raw = save(model.state_dict())
    path = tmp_path / "reader.safetensors"
    path.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    status = dict(
        complete=True, config=dict(camera="phase", together=False, steps=100), step=100, weights=digest
    )
    doc = tmp_path / "status.json"
    doc.write_text(json.dumps(status))
    pin = sha256(doc.read_bytes()).hexdigest()
    source = tmp_path / "original.png"
    ink = Folio((Glyph(1, 1, bytes([200, 56, 32, 0])),))
    source.write_bytes(ink.framed())

    def plan(*args):
        return parser().parse_args(
            [
                "--question",
                "Name?",
                "--source-frame",
                str(source),
                "--output",
                str(tmp_path / args[0]),
                *args[1:],
            ]
        )

    with pytest.raises(ValueError):
        run(plan("bad", "--status", str(doc), "--sha256", digest))
    r = run(plan("a", "--status", str(doc), "--sha256", pin))
    s = run(plan("b", "--model", str(path), "--sha256", digest, "--independent"))
    assert r["files"] == s["files"] and r["answer"]["projection"] is None
    assert s["companion"]["status"] == "refused" and not (tmp_path / "b" / "companion.png").exists()
    assert Folio.read((tmp_path / "a" / "answer.png").read_bytes()) == ink
    assert unpack((tmp_path / "b" / "answer.html").read_bytes()) == ink
    with pytest.raises(FileExistsError):
        run(plan("a", "--model", str(path), "--sha256", digest))
