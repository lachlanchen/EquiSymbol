from radial.stream_read_direction import ratio
from PIL import Image, ImageDraw


def test_horizontal_ink_and_quarter_turns():
    page = Image.new("L", (720, 960), 238)
    paint = ImageDraw.Draw(page)
    for v in range(23, 917, 34):
        for i, u in enumerate(range(40 + (v % 13), 665, 12)):
            paint.rectangle((u, v, u + 7 - (i % 3), v + 11 + (i % 5)), fill=32)
    d = ratio(page)
    assert d > 1.2
    assert ratio(page.transpose(Image.Transpose.ROTATE_90)) < 0.87
    assert abs(ratio(page.transpose(Image.Transpose.ROTATE_180)) - d) < 0.02


def test_rule_only_and_empty_are_ineligible():
    a = Image.new("L", (800, 650), 244)
    assert ratio(a) is None and ratio(a.resize((5, 8))) is None
    for x in range(51, 751, 40):
        ImageDraw.Draw(a).line((x, 35, x, 585), width=2, fill=0)
    assert ratio(a) is None
