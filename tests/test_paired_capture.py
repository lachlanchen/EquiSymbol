import numpy as np
from PIL import Image
import pytest
from equisymbol import paired_capture as p, stream_camera as sc, visual_grid as g
from radial.stream_folio import Glyph


def shape(i):
    v = np.zeros((12, 12), np.uint8)
    v[3:8, i] = 230
    return Glyph.from_image(Image.fromarray(v))


def make():
    keys = (None, "-", "Z", " ", "n", "字", "轉", None)
    bank = g.Grid(
        keys,
        (None, *map(shape, range(1, 7)), None),
        {s: k for k, s in enumerate(keys) if s},
        7,
    )
    return p.Camera(None, "cpu", "fake", bank)


def test_renaming_preserves_all_legacy_boundaries():
    ids = p.lc.symbols()[1]
    ink = np.random.default_rng(7).integers(0, 256, (18, 434), dtype="u1")
    r = (7, 0, 431, 18)
    for i in range(15):
        codes = np.random.default_rng(i).integers(0, len(ids), size=192)
        codes[::8] = 0
        codes[1::3] = codes[2::3]
        assert p.align(codes, r, 700, ink, ids) == p.lc.align(codes, r, 700, ink)
    with pytest.raises(ValueError):
        p.align(np.zeros(4, float), r, 700, ink, ids)


def test_repeated_and_unknown_east_asian_marks():
    cam = make()
    ink = np.zeros((20, 117), np.uint8)
    ink[4:17, 30:91] = 211
    v = [0, 5, 5, 6, 0, 6, 7, 0, 0]
    cuts = p.align(v, (0, 1, 117, 18), 82, ink, cam.register_ids)
    assert [c[4] for c in cuts] == [4, 5, 5, -1]
    assert [c[0] for c in cuts] == [0] + [c[2] for c in cuts[:-1]]
    image = Image.fromarray(255 - ink)
    view = p.merge(image, ink, [cuts], cam.register, cam.keys)
    obs = sc.Observation.from_reading(view, register=cam.register)
    assert len(obs) == 4 and obs.source.cells[-1] == obs.visual.cells[-1]
    assert obs.source.cells[-1] == Glyph.from_image(image.crop(obs.boxes[-1]))
    assert obs.visual.cells[1] == obs.visual.cells[2]
    with pytest.raises(ValueError):
        sc.Observation.from_reading(view, register=cam.register[::-1])


def test_join_uses_scripts_not_the_language_setting():
    image = Image.new("L", (100, 46), 255)
    ink = 255 - np.asarray(image)
    chars = (" ", "h", "-", "e") + tuple("x" * 91) + ("樹",)
    table = (shape(4),) * len(chars)

    def merge(a, b):
        lines = [
            [(j * 8, y, 8 + j * 8, y + 20, k, 0) for j, k in enumerate(row)]
            for y, row in zip((0, 24), (a, b))
        ]
        return list(p.merge(image, ink, lines, table, chars).cuts[:, 4])

    assert merge([1, 2], [3]) == [1, 3]
    assert merge([1, 3], [1]) == [1, 3, 0, 1]
    assert merge([95], [95, 1]) == [95, 95, 1]
    assert merge([95], [1]) == [95, 1]
    assert merge([1], [-1]) == [1, -1]
    assert merge([1, 0], [3]) == [1, 0, 3]


def test_camera_uses_16_bits_and_empty_lines(monkeypatch):
    import torch

    class Wide:
        def __call__(self, x):
            assert x.shape[1] == 32
            return torch.zeros((len(x), 192)), torch.full((len(x), 192), 8101)

    cam = make()
    cam.network = Wide()
    paths = cam._paths([np.zeros((32, n), np.uint8) for n in (810, 605, 1087, 760)])
    assert len(paths) == 4 and all(a.tolist() == [8101] * 192 for a in paths)
    monkeypatch.setattr(p.lc, "intervals", lambda _: ())
    r = next(cam.read([Image.new("L", (50, 50), 255)]))
    assert r.reading is None and r.reason
