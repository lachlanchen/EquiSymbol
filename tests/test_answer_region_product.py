from io import BytesIO
from types import SimpleNamespace
import numpy as np
import json
import pytest
from PIL import Image

from equisymbol import answer_with_region as app
from equisymbol.visual_dialogue import answer_region as r
from radial.ilm.tokens import lexicon


def receive(raw):
    output = app.Carrier.receive(lexicon(), raw)
    assert not output.corrections and len(output.ink.cells) == 1
    return output


def test_selection_exact_anonymous_pixels_and_plain_reuse(monkeypatch):
    y, x = np.indices((9, 16))
    rgb = np.stack([30 * x % 250, 30 * y % 247, 3 * x + 8 * y], -1).astype("uint8")
    image = Image.fromarray(rgb)
    sites = np.array([[True, False, True, False], [False, True, False, False]])
    field = r.Predicted(sites.astype(float), 0.0, 1.0e-13)
    meta, files = app.pack_selection(image, field, "pin")
    assert set(files) == {"region.png", "region.eqg", "mask.png"}
    assert meta["box"] == (0, 0, 12, 9)
    mask = r.expand(sites, image.size)
    np.testing.assert_array_equal(
        np.asarray(Image.open(BytesIO(files["mask.png"]))) > 0, mask
    )
    packet = receive(files["region.eqg"])
    assert packet.unidentified
    p = packet.ink.cells[0].pixels()
    selected = mask[:, :12]
    np.testing.assert_array_equal(p[selected, :3], rgb[mask])
    assert np.all(p[selected, 3] == 255)
    assert (p[~selected] == 0).all()
    assert app.reveal_packet(packet) == files["region.png"]
    monkeypatch.setattr(app, "MAX_TILE", 31)
    sizes, tiled = app.pack_selection(image, field, "pin")
    restored = np.vstack(
        [receive(tiled[t["file"]]).ink.cells[0].pixels() for t in sizes["tiles"]]
    )
    assert len(sizes["tiles"]) == 5
    np.testing.assert_array_equal(p, restored)


def test_null_selection_never_manufactures_a_glyph():
    x = Image.new("RGB", (15, 7))
    meta, files = app.pack_selection(
        x, r.Predicted(np.zeros((2, 2)), 0.0, 1e-14), "pin"
    )
    assert (
        set(files) == {"mask.png"}
        and not meta["tiles"]
        and meta["area"] == 0
        and meta["box"] is None
    )


def test_checkpoint_binding(tmp_path, monkeypatch):
    expected = tmp_path / "answer-region/fit.json"
    expected.parent.mkdir()
    other = tmp_path / "ink-prediction/fit-ink.json"
    other.parent.mkdir()
    other.write_text(json.dumps(dict(arm="ink", weights="second")))
    expected.write_text(
        json.dumps(
            dict(
                stage="fit",
                ink=app.sha256(other.read_bytes()).hexdigest(),
                parameters={"paired": 2309},
            )
        )
    )
    monkeypatch.setattr(app, "RECEIPT", expected)
    with pytest.raises(ValueError, match="different Ink"):
        app.Point(SimpleNamespace(about=dict(arm="ink", adapter_sha256="first")))


def test_original_refused():
    with pytest.raises(ValueError):
        app.Point(SimpleNamespace(about={"arm": "original"}))
