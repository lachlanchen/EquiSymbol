"""Camera geometry, isolation and the shared user path. No training files needed."""

from hashlib import sha256
from types import SimpleNamespace
from threading import RLock

from PIL import Image
import numpy as np
import pytest

from equisymbol import reading as api, setup_reader as setup, stream_room as web
from equisymbol.visual_dialogue import (
    print_page as camera,
    ink,
    reading,
    public,
    layout,
)
from radial.stream_folio import Glyph, Folio, png


@pytest.mark.parametrize("turns", range(4))
def test_edges(turns):
    base = np.arange(91).reshape(7, 13)
    oriented = np.rot90(base, -turns)
    test = [(0, 0, 1, 1), (2, 3, 6, 7), (0, 0, oriented.shape[1], oriented.shape[0])]
    boxes = camera.project((13, 7), test, turns, 0)
    for (x, y, r, b), (a, c, d, e) in zip(test, boxes, strict=True):
        assert np.array_equal(oriented[y:b, x:r], np.rot90(base[c:e, a:d], -turns))


@pytest.mark.parametrize("angle", [-3.5, 4.1])
def test_deskew_and_orientation(angle):
    import cv2

    size = 37, 23
    expected = [1, 3, 5, 7]
    x, y, r, b = expected
    matrix = cv2.getRotationMatrix2D(
        ((size[0] - 1) / 2, (size[1] - 1) / 2), -angle, 1.0
    )
    # OpenCV transforms pixel centres. Convert the four edges to that convention.
    corners = np.asarray([(x, y), (r, y), (r, b), (x, b)], np.float64) - 0.5
    rotated = cv2.transform(corners[None], cv2.invertAffineTransform(matrix))[0] + 0.5
    lo = np.maximum(0, np.floor(rotated.min(0)))
    hi = np.minimum(size, np.ceil(rotated.max(0)))
    assert np.array_equal(
        camera.project(size, [(23 - b, x, 23 - y, r)], 1, angle)[0], np.r_[lo, hi]
    )


def test_bounds_and_gaps():
    size = (10, 9)
    gap = Glyph.from_image(Image.new("L", (2, 2), 255), line=1, method="layout")
    actual = Glyph.from_image(Image.new("RGB", (4, 2)), line=2, box=(0, 0, 4, 2))
    data = SimpleNamespace(
        folio=Folio((gap, actual)),
        view=SimpleNamespace(orientation=SimpleNamespace(turns=0), deskew=0.0),
    )
    assert camera.positions(size, data) == (layout.Place(actual.box, 2, 0.0),)
    data.folio = Folio((gap,))
    assert (
        camera.positions(size, data)
        == camera.positions(size, None)
        == (layout.Place((0, 0, 10, 9), 0, 0.0),)
    )
    with pytest.raises(ValueError):
        camera.project(size, [actual.box], 0, np.nan)


def test_ingest_reuse_and_invalidate():
    class EmptyEye:
        calls = 0

        def read(self, data):
            self.calls += 1
            raise ValueError("Unrecognized")

    eye = EmptyEye()
    lens = camera.Camera(eye=eye)
    owner = SimpleNamespace(lock=RLock(), detector=None)
    reader = api.Reader(owner, camera=lens)
    assert reader.ingest("水").spelling() == "水"
    assert eye.calls == 0
    image = Image.new("RGB", (23, 18), "#453717")
    raw = png(image)
    q = reader.ingest(raw)
    assert lens.observe(q).reason == "no_optical_reading"
    assert lens.observe(q).item is q
    assert eye.calls == 1 and len(q.glyphs.cells) == 1
    restored = reading.restore(q.assets())
    assert restored.picture().tobytes() == image.tobytes()
    assert type(restored.page) is layout.Page
    edited = q.replace(0, Glyph.from_image(Image.new("RGB", image.size, "white")))
    assert type(edited.page) is layout.Page
    lens.observe(edited)
    assert eye.calls == 2
    chat = web.Chat(owner, lens)
    pic = chat.unpack(dict(kind="image", value=web.ui.encoded(raw)))
    assert eye.calls == 3 and pic.assets() == q.assets()
    assert lens.observe(pic).reason == "no_optical_reading" and eye.calls == 3


@pytest.mark.parametrize("options", [{}, {"model": "public"}])
def test_public_ordinary_interface(monkeypatch, options):
    owner = SimpleNamespace(lock=RLock(), detector=None)
    monkeypatch.setattr(public, "load", lambda device, eye: owner)
    monkeypatch.setattr(api.printed_question, "Eye", lambda: object())

    def old(*a, **kw):
        pytest.fail("Attempted to load a private detector")

    monkeypatch.setattr(api.runtime, "load", old)
    with api.open_reader(**options) as reader:
        assert isinstance(reader.camera, camera.Camera)
        original = reader.ingest("What is a mountain?")
        assert reader.ingest(original).assets() == original.assets()
        assert reader.ingest(png(Image.new("L", (7, 7), 25))).page.size == (7, 7)
    for opt in [
        dict(books="index"),
        dict(expected="wrong"),
        dict(print_mode="off"),
        dict(selector="here"),
    ]:
        with pytest.raises(ValueError):
            with api.open_reader(model="public", **opt):
                pytest.fail("Unexpected combination")


def test_mount_without_duplicate_and_reject_partial(tmp_path, monkeypatch):
    src = tmp_path / "shared"
    src.mkdir()
    target = tmp_path / "runtime" / "base"
    weight = b"real bytes"
    monkeypatch.setattr(
        setup,
        "release",
        lambda: dict(
            files=[
                dict(
                    file="small.bin",
                    bytes=len(weight),
                    sha256=sha256(weight).hexdigest(),
                )
            ]
        ),
    )
    with pytest.raises(ValueError):
        setup.mount(src, target)
    assert not target.exists()
    path = src / "small.bin"
    path.write_bytes(weight)
    setup.mount(src, target)
    assert (target / path.name).samefile(path)
    assert (target / path.name).is_symlink()
    with pytest.raises(FileExistsError):
        setup.mount(src, target)
    path.write_bytes(weight[::-1])
    with pytest.raises(ValueError):
        setup.verify(target)


def test_line_model_reproduces_original():
    reader = camera.Camera()
    raw = (web.ui.UI.parent / "sight_ui/examples/train-question-0.jpg").read_bytes()
    source = ink.photo(raw)
    q = reader.ingest(raw)
    seen = reader.observe(q)
    assert (
        seen.cuts and seen.cuts.glyphs == seen.inspection.capture.folio.strip_labels()
    )
    assert len(q.positions) > 1
    assert reading.restore(q.assets()).picture().tobytes() == source.tobytes()
    for pos, cell in zip(q.positions, q.glyphs.cells, strict=True):
        assert cell == cell.anonymous()
        assert cell.rgba == source.crop(pos.box).convert("RGBA").tobytes()
