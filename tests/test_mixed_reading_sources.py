import pytest
from PIL import Image
from research.mixed_reading import sources as s
from radial.stream_folio import png


def sample(color, num):
    return dict(
        id=num,
        question_type="multiple-choice",
        question=f"What is shown? <image 1> ({num})",
        image_1=dict(bytes=png(Image.new("RGB", (43, 44), color))),
        options="['another item','<image 1>']",
    )


def test_swap_replays():
    raw = [sample("red", 0), sample("red", 1), sample("blue", 2)]
    items, totals = s.inventory(raw)
    assert totals["placements"] == 6 and totals["picture_option"] == 3
    first = items[0]
    other, rep = s.swap(items, 0)
    assert other["id"] == 2 and rep == [1, 1]
    orig = s.packet(first, first, first["slots"], raw[0])
    donor = s.packet(first, other, rep, raw[2])
    striped = []
    for data in (orig, donor):
        a = s.m.runs(s.reading.restore({"glyphs.eqg": data}))
        assert len(a) == 5 and a[1] == a[3]
        striped.append(a)
    assert striped[0][::2] == striped[1][::2] and striped[0][1] != striped[1][1]


def test_no_invalid():
    one = sample("black", 0)
    with pytest.raises(ValueError):
        s.swap(s.inventory([one])[0], 0)
    one["question"] = "<image 21>"
    with pytest.raises(ValueError):
        s.split(one)
