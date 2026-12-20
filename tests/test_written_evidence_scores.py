import numpy as np
from io import BytesIO
from zipfile import ZipFile

from PIL import Image
import pytest
from research.written_evidence import score as s, emit, close
from equisymbol.visual_dialogue import visual_quote as v


def test_ambiguous_totals_do_not_count():
    record = dict(
        entities=dict(date="12/03/2019", total="1030.99"),
        words=[" 12/03/2019 ", "RM 1,030.99"],
        bboxes=[[0, 0, 8, 4], [8, 2, 19, 4]],
        image_size=dict(width=20, height=10),
    )
    b, reason = s.locate(record)
    assert not reason and b == [((0, 0, 8, 4),), ((8, 2, 19, 4),)]
    record["words"].append("1030.99")
    record["bboxes"].append([13, 5, 19, 9])
    assert s.locate(record) == (None, ["total_multiple"])
    record["words"].pop()
    record["bboxes"].pop()
    record["bboxes"][0][2] += 1
    assert s.locate(record) == (None, ["overlapping"])
    assert s.entity("MYR1,030.00", True) == "1030.00"
    assert s.entity("1,03.00", True) == "1,03.00"


def test_contains_but_doesnt_point():
    a = (0, 0, 8, 4)
    b = (8, 2, 19, 4)
    both = (0, 0, 20, 10)
    x = s.measure([(a,), (b,)], [both, both], (20, 10), [True, True])
    assert x["exact"] and not x["located"]
    assert all(v["half"] and not v["hit"] for v in x["fields"])
    y = s.measure([(a,), (b,)], [a, b], (20, 10), [False, True])
    assert not y["joint"] and y["located"]
    assert y["fields"][1]["joint"]
    z = s.measure([(a,), (b,)], [None, (9, 2, 12, 4)], (20, 10), [True, False])
    assert not z["located"]
    r = s.report([dict(result=dict(across=y, before=x))] * 64)
    assert s.decision(r, "before", 64)
    assert r["against"]["before"]["located"]["ci"] == [1.0, 1.0]
    assert not s.decision(r, "before", 65)


def test_round_trip_and_detect_shift():
    im = Image.new("RGB", (220, 418), "white")
    p = np.zeros((17, 9), np.float32)
    p[5:9, 3:6] = 1.0 / 12
    q = v.Quote.make(im, p)
    fd = BytesIO()
    with ZipFile(BytesIO(), "w") as out:
        item = emit.save_plane(q, None, out, set())
        item.update(
            box=list(q.box),
            size=list(im.size),
            full=list(q.box),
            matrix=emit.generate.record(fd, p.reshape(1, -1)),
        )
        fd.seek(0)
        close.check_crop(item, fd, out, im, p.shape, im.size, set())
        item["full"][0] += 1
        fd.seek(0)
        with pytest.raises(ValueError):
            close.check_crop(item, fd, out, im, p.shape, im.size, set())
