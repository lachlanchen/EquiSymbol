"""The same visual request after loading a collection, rebuilding and re-entering ink."""

from hashlib import sha256
import json

from PIL import Image
import numpy as np
import pytest
import torch

from test_visual_language import files, system  # noqa:F401
from equisymbol import read_collection as cli
from equisymbol.collection import CollectionReader, represent, resolve, CAMERA_SHA, SCHEMA
from equisymbol.evidence_pair import Selector
from equisymbol.glyph_projection import Posterior
from radial.ilm.tokens import vocabulary
from radial.stream_ink_sheet import unpack
from radial.stream_folio import Glyph


@torch.inference_mode()
def test_same_pictures(system, tmp_path):  # noqa:F811
    model = CollectionReader(system.context, system.layer, Selector())
    g = Glyph.from_image(Image.new("RGB", (32, 23), "#25415b"))
    docs = [
        ("River", "Water flows into the sea."),
        ("Valley", model.layer.prepare("The ", g, " road.")),
        ("City", "Summer fair"),
    ]
    keep = model.open(docs)
    n = len(keep._book.pictures.cells)
    first = keep.request("Road")
    later = keep.request("河流")
    assert n == len(keep._book.pictures.cells) and later.articles is first.articles
    assert first.pictures._ids is not later.pictures._ids
    for q, record in (("Road", first), ("河流", later)):
        a = model.read(record)
        b = model.ask(q, docs)
        assert a.location == b.location and a.spelling == b.spelling and a.chosen == b.chosen
        assert a.evidence.fingerprint == b.evidence.fingerprint
        details, payload = represent(model, a)
        assert details["spelling"]["text"] == a.spelling
        w = unpack(payload["visual.html"])
        assert unpack(payload["original.html"]).fingerprint == a.evidence.fingerprint
        z = np.frombuffer(payload["simplex.f32"], dtype="<f4").reshape(details["simplex"]["shape"])
        assert Posterior(w, torch.tensor(z)).map().text == a.spelling
        names, bb = represent(model, a, pictures_only=True)
        assert "spelling" not in names and "simplex.f32" not in bb
        assert bb["visual.html"] == payload["visual.html"]


def test_cli(system, tmp_path, monkeypatch):  # noqa:F811
    name = tmp_path / "request.json"
    model = CollectionReader(system.context, system.layer, None)
    (tmp_path / "m.png").write_bytes(image_bytes("navy"))
    pages = [
        {"title": "Town", "body": ["A ", {"mark": "m.png"}, " ."]},
        {"title": "Canal", "body": "Deep water"},
    ]
    name.write_text(
        json.dumps(
            {"questions": ["Where?", {"tokens": list(vocabulary().encode("Where?"))}], "articles": pages}
        )
    )
    monkeypatch.setattr(CollectionReader, "load", classmethod(lambda *a, **k: model))
    root = tmp_path / "new"
    cli.main(
        [str(name), "--manifest", "x", "--checksum", "123", "--selection", "all", "--output", str(root)]
    )
    meta = json.loads((root / "result.json").read_bytes())
    left, right = meta["answers"]
    assert left["address"] == right["address"] and left["spelling"] == right["spelling"]
    for f, stamp in meta["files"].items():
        assert sha256((root / f).read_bytes()).hexdigest() == stamp
    tape = left["files"]["original.html"]
    reenter = cli.field(model.layer, root, [{"ink": tape}, " ..."])
    assert len(reenter) >= 5


def image_bytes(color):
    from radial.stream_folio import png

    return png(Image.new("RGB", (19, 29), color))


def test_refuse_stale_and_misaddressed(tmp_path):
    p = tmp_path / "release.json"
    f = tmp_path / "data"
    f.write_bytes(b"z")
    c = dict(file="data", bytes=1, sha256="1" * 64)
    p.write_text(
        json.dumps(
            dict(format=SCHEMA, eye=CAMERA_SHA, backbone={}, parts=dict(reader=c, camera=c, linked=c))
        )
    )
    pin = sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Unknown collection"):
        resolve(p, "1" * 64)
    assert resolve(p, pin)[1]["camera"][0] == f
    f.write_bytes(b"xx")
    with pytest.raises(ValueError, match="length"):
        resolve(p, pin)
    with pytest.raises(ValueError, match="directory"):
        cli.image_path(tmp_path, "../media/out.png")
    with pytest.raises(ValueError, match="one source"):
        cli.article(tmp_path, None, {"title": "a", "image": "bad"})
