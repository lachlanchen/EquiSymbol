from io import BytesIO

from PIL import Image, ImageDraw, ImageFont
import pytest
import torch
from radial import stream_image_input as camera
from radial.stream_codec import StreamCodec
from radial.stream_folio import Glyph, Folio
from radial.stream_open_print import OpenPrint
from radial.stream_raster import Tiles


def sample():
    image = Image.new("L", (520, 152), 255)
    d = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", 27)
    d.multiline_text(
        (10, 10),
        "Quiet shapes cover a page.\nNo name for this picture.\nTwo more lines.",
        font=font,
        spacing=12,
        fill=0,
    )
    f = BytesIO()
    image.save(f, "PNG")
    return f.getvalue()


def test_visual_path(monkeypatch):
    torch.set_num_threads(1)
    import cv2

    cv2.setNumThreads(1)
    raw = sample()
    base = OpenPrint.load(illustrated=True).observe(raw)

    def banned(*a, **kw):
        raise AssertionError("unexpected spelling or language code")

    for fn in [StreamCodec.project, StreamCodec.load]:
        monkeypatch.setattr(StreamCodec, fn.__name__, banned)
    monkeypatch.setattr(Tiles, "load", banned)
    light = camera.ImageInput.load(illustrated=True)
    seen = light.observe(raw)
    assert seen.raw == base.capture.folio.strip_labels()
    assert len(seen.cuts) > 30
    assert seen.bounds == base.bounds
    for flag in (False, True):
        a, b = base.view(regions=flag), seen.view(regions=flag)
        assert a.visual.strip_labels() == b.visual
        assert (a.origins, a.boxes) == (b.origins, b.boxes)
        assert all(g == g.anonymous() for g in b.visual.cells)
    projected = camera.ImageInput.load(illustrated=False, compact=False).observe(raw)
    assert projected.raw == seen.raw
    assert projected.cuts == seen.cuts
    with pytest.raises(ValueError):
        projected.view(regions=True)


def test_gaps():
    from radial.stream_raster import special

    gaps = camera.Breaks()
    for c in (" ", "\n"):
        assert (gaps.tile(c) == special()[c]).all()
    for c in (None, "\t", "x"):
        with pytest.raises(ValueError):
            gaps.tile(c)


def test_alignment():
    grey = Image.new("L", (8, 14), 140)
    g = Glyph.from_image(grey, suggested="A")
    a = g.anonymous()
    box = (2, 3, 10, 17)
    camera.Ordered(Folio((a, a)), (0, None), (box, box))
    for page, ids, boxes in [
        ((g,), (0,), (box,)),
        ((a,), (True,), (box,)),
        ((a,), (None,), (None,)),
        ((a, a), (1, 1), (box, box)),
        ((a, a), (1, 2), (box,)),
    ]:
        with pytest.raises(ValueError):
            camera.Ordered(Folio(page), ids, boxes)


def test_illustration_has_no_label(monkeypatch):
    from radial.stream_inline import Mark

    torch.set_num_threads(1)
    model = camera.ImageInput.load(illustrated=True, compact=False)
    patch = (6, 5, 92, 48)
    monkeypatch.setattr(model.regions, "candidates", lambda _: (Mark(patch, 0.99),))
    blob = sample()
    answer = model.read(blob)
    assert answer.origins.count(None) == 1
    j = answer.origins.index(None)
    assert answer.boxes[j] == patch
    assert answer.visual.cells[j] == Glyph.from_image(Image.open(BytesIO(blob)).crop(patch))


def test_selection_needs_complete_parity_and_time():
    from research.replay_stream_image_input import eligibility, ARMS, MODES

    estimates = {k: {"median": 4 - i} for i, k in enumerate(MODES)}
    assets = {k: {"model_bytes": 4 - i} for i, k in enumerate(MODES)}
    counts = {k: {arm: dict(pages=490, exact=490) for arm in ARMS} for k in MODES[1:]}
    assert eligibility(counts, estimates, assets) == "line"
    counts["line"]["detect"]["exact"] -= 1
    assert eligibility(counts, estimates, assets) == "compact"
    estimates["compact"]["median"] = 4.1
    assert eligibility(counts, estimates, assets) == "original"
