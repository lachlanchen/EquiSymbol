"""A user can still see and pass on a drawing the camera declines to name."""

from dataclasses import replace
from io import BytesIO
import pytest
from PIL import Image, ImageDraw
import torch

from radial import stream_ink_profile as profile
from radial.stream_brush_field import DeferredReader
from radial.stream_brush import Brush
from radial.stream_feature_bridge import Bridge
from radial.stream_feature_carrier import FeatureCamera, Plane, COUNT
from radial.stream_folio import png


@pytest.fixture(scope="module")
def testeye():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(352)
        model = Brush(COUNT).requires_grad_(False).eval()
    return Bridge(
        FeatureCamera(DeferredReader(model, [chr(0x20000 + i) for i in range(COUNT)], None), "68" * 32)
    )


def picture():
    image = Image.new("RGBA", (27, 38), (255, 255, 255, 157))
    ImageDraw.Draw(image).line([(3, 18), (24, 1), (10, 30), (22, 21)], (10, 7, 15, 255), 3)
    return image


def test_display_foreign(testeye):
    original = picture()
    x = testeye.camera.planes([original])[0]
    foreign = replace(x, model=b"\x15" * 32).to_bytes()
    report, files = profile.read(foreign, True, None)
    assert report["reading"] is None
    assert files["layer.eqv"] == foreign
    assert Image.open(BytesIO(files["image.png"])).convert("RGBA").tobytes() == original.tobytes()
    with pytest.raises(ValueError):
        profile.read(foreign, True, testeye, inspect=True)
    new, reloaded = profile.read(foreign, True, testeye)
    assert new["source"] == "recaptured" and not new["edited"]
    assert reloaded["layer.eqv"] == x.to_bytes()


def test_edited_is_never_used_implicitly(testeye):
    original = png(picture())
    unmarked, files = profile.read(original, False, testeye)
    assert unmarked["reading"]["text"] is None and unmarked["reading"]["decision"] == "uncertain"
    value = chr(0x20003)
    edit, changed = profile.read(files["layer.eqv"], True, testeye, inspect=True, edit=value)
    assert edit["reading"]["text"] == value and edit["edited"]
    assert files["image.png"] == changed["image.png"]
    assert profile.read(changed["layer.eqv"], True, testeye, inspect=True, edit="")[1] == files
    assert profile.read(changed["layer.eqv"], True, testeye)[1] == files
    assert (
        Plane.from_bytes(files["layer.eqv"]).features == Plane.from_bytes(changed["layer.eqv"]).features
    )


def test_white_and_malformed(testeye):
    blank = png(Image.new("L", (27, 38), 255))
    assert profile.read(blank, False, testeye)[0]["reading"]["decision"] == "blank"
    with pytest.raises(ValueError):
        profile.read(blank, False, testeye, edit=chr(0x20003))
    with pytest.raises(ValueError):
        profile.read(blank, False, None)
    with pytest.raises(ValueError):
        profile.read(blank, False, testeye, inspect=True)
    with pytest.raises(ValueError):
        profile.source(png(Image.new("L", (1025, 1025), 0)))


def test_rejects_bad_model_before_opening_files(tmp_path):
    card = tmp_path / "reader.json"
    card.write_text("{}")
    with pytest.raises(ValueError):
        profile.load(card, "bad")
