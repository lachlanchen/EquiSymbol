"""The page reader must preserve raw ink even when the working alphabet is wrong."""

from types import SimpleNamespace
from hashlib import sha256
import json
import pytest
import torch
from safetensors.torch import save
from PIL import Image, ImageFont, ImageDraw
from radial.stream_ink_sheet import unpack
from radial.ilm.paper import BookInput
from radial.ilm.library import Entry
from equisymbol.edition import Edition, attach
from equisymbol.optics import OpticalInput


def test_open_paper_without_writer():
    layer = BookInput("trained")
    lookup = []

    def one(title):
        lookup.append(title)
        return Entry(layer.stream("ordinary entry").visual, "public")

    d = Edition(one, layer=layer, optics=OpticalInput(layer.stream("A.")))
    page = Image.new("L", (300, 96), 255)
    ImageDraw.Draw(page).text((8, 12), "BEACON", font=ImageFont.truetype("DejaVuSans.ttf", 40), fill=0)
    obs = d.open(page, match=True)
    assert len(lookup) == 1
    info, files = obs.bundle(d.model)
    assert info["status"] == "located" and "answer.png" not in files
    assert unpack(files["title.html"]) == lookup[0]
    assert unpack(files["crop.html"]) == obs.observed
    assert unpack(files["observed.html"]).cells == obs.exposure.original.cells
    assert info["camera"]["positions"][0]["box"]
    assert all(sha256(files[k]).hexdigest() == h for k, h in info["files"].items())
    json.dumps(info, allow_nan=False)
    with pytest.raises(ValueError):
        d.write(obs)


def test_missing_collection_and_mixed_input():
    layer = BookInput("trained")
    desk = Edition(lambda _: None)
    v = desk.open("How ", layer.stream("many?"))
    assert v.visit.entry is None and v.observed == v.visit.reference.title
    a, f = v.bundle(desk.model)
    assert "camera" not in a and "crop.html" not in f and a["status"] == "absent"
    assert unpack(f["question.html"]) == layer.stream("How many?").visual
    assert "optics" not in vars(desk)


def test_pinned_shared_pointer(tmp_path):
    model = SimpleNamespace(
        start=torch.nn.Linear(384, 128, bias=False), slots=torch.nn.Linear(256, 256, bias=False)
    )
    parent = SimpleNamespace(writer=SimpleNamespace(model=model, device="cpu"), mode="address")
    head = tmp_path / "correction"
    weights = dict(gate=torch.ones(1, 384), offset=torch.zeros(1))
    for rank in (0, 4):
        if rank:
            weights.update(relative_left=torch.ones(4, 384), relative_right=torch.ones(4, 256))
        head.write_bytes(save(weights))
        sig = sha256(head.read_bytes()).hexdigest()
        pen = attach(parent, head, sig)
        assert (pen.head.first if rank else pen.head.left).data_ptr() == model.start.weight.data_ptr()
        with pytest.raises(ValueError):
            attach(pen, head, sig)
        with pytest.raises(ValueError):
            attach(parent, head, "0" * 64)
