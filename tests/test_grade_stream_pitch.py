from dataclasses import dataclass
import numpy as np
from PIL import Image
import pytest

from radial import stream_mark_pitch as model
from radial.stream_folio import Glyph, Folio
from radial.stream_run_camera import Plan, join
from research import grade_stream_pitch as grade


@dataclass(frozen=True)
class Fixed:
    confidence: float
    threshold: float = 0.95
    digest: str = "example"

    def plan(self, image):
        if self.confidence <= self.threshold:
            return Plan(-1, 0, self.confidence, ())
        return Plan(0, 2, self.confidence, (image.width // 2,))


def sample():
    rand = np.random.default_rng(351)
    a = rand.integers(1, 255, (120, 240, 4), dtype=np.uint8)
    a[:, :, 3] = 0
    a[15:-15, 20:108, 3] = 255
    a[22:-12, 161:176, 3] = 255
    a[15:-15, 20:108, :3] = 0
    a[22:-12, 161:176, :3] = 0
    return Image.fromarray(a)


def test_bounded_acceptance():
    im = sample()
    assert model.Partition(Fixed(0.5), 19).plan(im).count == 0
    p = model.Partition(Fixed(0.5001), 19).plan(im)
    assert p.count == 2
    cells = Folio(tuple(Glyph.from_image(im.crop(box)) for box in p.boxes(im.size)))
    assert join(cells, False).tobytes() == im.tobytes()
    assert model.Partition(Fixed(0.8), 19, "checked").plan(im).count == 0


def test_recapture_and_flags():
    item = dict(
        whole=False,
        matched=True,
        proposal=2,
        levels=[[8, None], [22, 12]],
        checks=dict(checked=False, margin=False, resolution=False, pitch=True),
    )
    assert grade.flags(item)["pitch"]
    for k, v in [("proposal", 3), ("matched", False), ("whole", True)]:
        with pytest.raises(AssertionError):
            grade.flags(dict(item, **{k: v}))


def test_no_disclosure():
    im = sample()
    q = dict(
        kind="one",
        source="unassigned",
        id=7363,
        boxes=[[0, 0, *im.size]],
        vertical=False,
        family="local-only",
    )
    out = dict(
        mode="whole", length=1, boxes=q["boxes"], frames=["local.png"], seconds=0.3, cells="anonymous"
    )
    scored = grade.prior.grade(
        q,
        dict(
            source="local-only",
            old=out,
            new=out,
            equal=out["boxes"],
            aspect=grade.emit.common.aspect(im.size),
        ),
        im,
    )
    stats = grade.groups([dict(earlier=True, results=dict(pitch=scored))], "pitch")
    assert stats["one"]["new"]["complete"] == 1
    for s in ("local", "7363", "seconds"):
        assert s not in str(stats)


def test_axis_is_only_meaningful_on_a_run():
    compare = grade.emit.identity
    page = dict(mode="original", axis=None, boxes=[[0, 0, 8, 8]])
    assert compare(page) == compare(dict(page, axis=-1))
    assert compare(page) != compare(dict(page, axis=-1, boxes=[[1, 0, 8, 8]]))
    with pytest.raises(AssertionError):
        compare(dict(page, axis=0))
    assert compare(dict(page, mode="run", axis=0)) != compare(dict(page, mode="run", axis=1))
