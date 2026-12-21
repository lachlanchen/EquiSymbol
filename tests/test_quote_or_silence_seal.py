from PIL import Image
import pytest
from research.quote_or_silence import seal as v


def test_inclusive_and_absence():
    r = {"separated": {"threshold": 0.1}, "confidence": {"threshold": None}}
    assert v.e.policy({"separated": 0.1, "confidence": 0.0001}, r) == {
        "always": True,
        "separated": True,
        "confidence": True,
        "odds": True,
    }
    bad = dict(failure="width", detected=960)
    assert v.validate(bad, None, {}, None, []) is None
    with pytest.raises(AssertionError):
        v.validate({**bad, "decisions": {"separated": False}}, None, {}, None, [])
    with pytest.raises(ValueError):
        v.e.policy({"separated": 0.5}, r)


def test_physical_identity():
    im = Image.new("RGBA", (128, 64), "white")
    im.putpixel((14, 4), (0, 0, 0, 255))
    box = [13, 3, 45, 35]
    shapes = v.Folio((v.Glyph.from_image(im.crop(box)),))
    raw = v.e.serialize(shapes)
    tape = v.prior.picture(raw)
    assert tape == shapes
    names = v.prior.decoder(shapes.cells)
    scores = {"confidence": 0.4, "separated": 0.7}
    rules = {k: {"threshold": 0.3} for k in scores}
    row = dict(
        left=1,
        right=2,
        boxes=[box],
        detected=7,
        failure=None,
        original="raw",
        working="raw",
        spelling=names.text,
        holes=list(names.holes),
        scores=scores,
        decisions=v.e.policy(scores, rules),
    )

    def get(key):
        assert key == "raw"
        return tape

    v.validate(row, im, rules, get, scores)
    im.putpixel((22, 5), (22, 0, 0, 255))
    with pytest.raises(AssertionError):
        v.validate(row, im, rules, get, scores)
    assert v.agree(row, row) == (True, True, 0)
    assert v.agree(row, dict(row, original="other")) == (False, True, 0)
    with pytest.raises(AssertionError):
        v.validate(dict(row, left=4), im, rules, get, scores)


def test_timing_use_single_head():
    a = dict(
        detected=7,
        failure=None,
        original="a",
        working="b",
        spelling="",
        decisions={"separated": False, "all": True},
        scores={"separated": -0.3, "all": 0.5},
    )
    b = dict(a, decisions={"separated": False}, scores={"separated": -0.3})
    assert v.agree(a, b) == (True, True, 0)
    b["decisions"]["separated"] = True
    assert v.agree(a, b) == (True, False, 0)
