"""Visual streams with inserted pictures and ordinary text in drawing order."""

from dataclasses import asdict
from types import SimpleNamespace
from pathlib import Path
import random
from PIL import Image
import numpy as np
import pytest
from radial.stream_actions import Alphabet, Spellings
from radial.stream_raster import Tiles
from radial.stream_codec import StreamCodec
from radial.stream_tape import Joint
from radial.stream_folio import Glyph, Folio
from radial.stream_inline import Mark
from radial.stream_paragraph import combine, original_bounds
from radial.stream_capture import upright
from radial.stream_local_words import prepare, realize, END
from research.emit_stream_inline import optimize
from research.grade_stream_inline import matches, count, dev_recount, clean_ink


@pytest.fixture(scope="module")
def joint():
    return Joint(
        Alphabet.native(
            Spellings(Tiles.load()),
            StreamCodec.load(Path(__file__).resolve().parents[1] / "models/glyph-stream/bytes.json"),
        )
    )


def scene(image, items, turns=0):
    view = SimpleNamespace(orientation=SimpleNamespace(turns=turns), deskew=0)
    cells = []
    for box, s in items:
        cells.append(
            Glyph.from_image(image.crop(box), box=box, suggested=s, method="ink", confidence=0.99)
        )
    return SimpleNamespace(view=view, folio=Folio(tuple(cells)))


def test_typed_and_unknown_before_encoding(joint):
    raw = np.random.default_rng(241).integers(256, size=(40, 120, 4), dtype="u1")
    im = Image.fromarray(raw)
    rec = scene(im, [((40 * i, 0, 40 * i + 40, 40), c) for i, c in enumerate("A丈B")])
    mark = Mark((45, 5, 78, 38), 0.94)
    mix = combine(im, rec, [mark], joint.alphabet.spelling)
    assert mix.origins == (0, None, 2) and mix.positions == (1,)
    assert mix.surface.project() == "A\ufffcB"
    assert mix.raw.folio.cells[1].suggested == "丈"
    restored, record = joint.transfer(mix.surface)
    assert len(restored.objects) == record["distinct"] == 1
    assert restored.cells.cells[1].rgba == im.crop(mark.box).tobytes()
    env = prepare(joint, mix.surface, "Show the picture")
    assert env.images.cells[0].rgba == mix.surface.cells[1].rgba
    output = realize(joint, env.images, (*joint.alphabet.encode("图"), joint.start, END))
    assert output.visual.cells[-1].rgba == im.crop(mark.box).tobytes()


def test_blank_camera_does_not_delete_objects(joint):
    picture = Image.new("RGB", (58, 26), "beige")
    rec = scene(picture, [])
    marks = [Mark((35, 0, 58, 22), 0.8), Mark((1, 4, 31, 26), 0.9)]
    out = combine(picture, rec, marks, joint.alphabet.spelling)
    assert out.boxes == (marks[1].box, marks[0].box) and out.positions == (0, 1)
    assert not len(combine(picture, rec, (), joint.alphabet.spelling).surface)


def test_rotated_boxes():
    m = np.zeros((64, 95, 4), "u1")
    m[13:41, 15:67] = 255
    raw = Image.fromarray(m)
    for k in range(4):
        fresh = upright(raw, scene(raw, [], k).view)
        rec = scene(fresh, [(fresh.getbbox(), "O")], k)
        assert list(original_bounds(rec, raw)) == [(15, 13, 67, 41)]


def test_calibration_identity():
    rng = random.Random(33)
    for _ in range(50):
        rows = [[(8 * i, 2, 8 * i + 8, 14) for i in range(k)] for k in range(4)]
        proposals = []
        dev = []
        for gold in rows:
            options = []
            for j in range(15):
                x = rng.randrange(23)
                w = rng.randint(6, 15)
                options.append(Mark((x, 2, x + w, 14), rng.choice((0.3, 0.4, 0.5, 1.0))))
            proposals.append(options)
            dev.append(dict(gold=gold, response=dict(arms=dict(camera=list(map(asdict, options))))))
        assert optimize(rows, proposals, False) == dev_recount(dev, "camera")
    assert count(matches([(1, 0, 7, 4), (7, 0, 13, 4)], [(1, 0, 13, 4), (1, 0, 7, 4)])) == 2
    assert count(matches([], [(4, 5, 6, 7)])) == 0
    assert count(matches([(4, 5, 6, 7)], [])) == 0


def test_clean_cut_needs_coverage_and_purity():
    a = np.ones((10, 25), "i8")
    summed = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    good = clean_ink(
        summed, [(1, 0, 21, 10)], [(2, 0, 21, 10), (1, 0, 19, 10), (1, 0, 24, 10), (0, 0, 21, 10)]
    )
    assert good.tolist() == [[True, False, False, True]]
