from types import SimpleNamespace as Bundle
from PIL import Image
import numpy as np
import pytest
import torch
from equisymbol import quick_reading as app, stream_camera as live
from radial.stream_folio import Folio, Glyph
from research.quick_reading import result as stats, measure


def cell(colour, shape=(2, 2)):
    return Glyph.from_image(Image.new("RGB", shape, colour))


def source():
    page = Image.new("RGB", (12, 3), "white")
    page.putpixel((6, 1), (137, 10, 48))
    unknown = Glyph.from_image(page.crop((6, 0, 7, 3)))
    bank = (cell("white"), cell("black"), cell("black"))
    rows = [
        [0, 0, 2, 3, 1, 0],
        [2, 0, 3, 3, 0, 1],
        [3, 0, 4, 3, 2, 0],
        [6, 0, 7, 3, -1, 0],
        [7, 0, 11, 3, 1, 0],
    ]
    sample = Bundle(
        original=page,
        cuts=np.asarray(rows),
        visual=Folio((bank[1], bank[0], bank[2], unknown, bank[1])),
    )
    return bank, sample


def test_every_interval_and_mutable_source():
    bank, capture = source()
    eager = live.Observation.from_reading(capture, register=bank)
    delayed = app.Capture(bank)(capture)
    capture.original.paste("red", (0, 0, 12, 3))
    capture.cuts[:, :] = 77
    delayed.original.paste("green", (0, 0, 12, 3))
    assert delayed.inserted == (1,) and delayed.unrecognised == (3,)
    for j in range(1, len(delayed) + 1):
        for i in range(j):
            assert eager.region(i, j) == delayed.region(i, j)
            assert all(
                delayed.stream(i, j, proposed=p) == eager.stream(i, j, proposed=p)
                for p in [True, False]
            )
    assert delayed.export().source == eager.source
    assert delayed.original.getpixel((6, 1)) == (137, 10, 48)


def test_no_unrequested_crops(monkeypatch):
    bank, sample = source()
    reads = []
    original = Image.Image.crop

    def spy(self, r):
        reads.append(r)
        return original(self, r)

    monkeypatch.setattr(Image.Image, "crop", spy)
    page = app.Capture(bank)(sample)
    assert reads == [page.boxes[3]]
    page.stream(0, 4, proposed=True)
    assert reads == [page.boxes[3]]
    page.stream(1, 3)
    assert reads == [page.boxes[3], *page.boxes[1:3]]


@pytest.mark.parametrize(
    "offset,value",
    [((3, 0), 4), ((0, 3), 7), ((2, 4), 67), ((4, 5), 1), ((0, 4), -2), ((2, 4), 0)],
)
def test_malformed_capture(offset, value):
    bank, sample = source()
    sample.cuts[offset] = value
    with pytest.raises(ValueError):
        app.Capture(bank)(sample)


def test_physical_identity_across_class_and_unknown_aliases():
    bank, capture = source()
    photo = app.Capture(bank)(capture)
    # Assign every bitmap the same key, and repeat one bitmap across two symbols.
    calls = []

    def identify(x):
        calls.append(x)
        return 3

    def lookup(eye, g):
        return torch.arange(len(g)), 1

    sys = Bundle(
        _key=identify,
        language=Bundle(writer=Bundle(writer=Bundle(camera=None))),
        cache=Bundle(lookup=lookup),
        device="cpu",
    )
    state = app.Indexed(sys, photo)
    assert state.paper.tolist() == [4, 1, 4, 3, 4]
    assert state.keys.tolist() == 5 * [3]
    assert len(calls) == 3 and state.optics.tolist() == list(range(5))
    assert photo.visual.cells[3] == photo.stream(3, 4).cells[0]


def test_balanced_crossover_and_unequal_clocks():
    for b in range(12):
        for j in range(3):
            assert len(set(measure.order(r, b)[j] for r in range(3))) == 3
    x = np.asarray([1.0, 40.0])
    y = np.asarray([2.0, 18.0])
    res = stats.ratio(x, y, np.asarray([[0, 0], [0, 1], [1, 1]]))
    assert res["estimate"] == 2.05 and res["interval"][0] < 1.0
    c = stats.Check()
    c.add(
        {"details": "ok", "probability": 0.4},
        {"details": "ok", "probability": 0.4000009},
        0,
    )
    c.add(
        {"details": "not ok", "probability": 0.4},
        {"details": "ok", "probability": 0.4},
        1,
    )
    assert c.disagreements == 1 and c.first["at"] == 1
