from threading import RLock
from types import SimpleNamespace as NS
from io import BytesIO

import pytest
from PIL import Image

from equisymbol.visual_dialogue import (
    reading,
    layout,
    photograph as ph,
    print_page,
    paper_view as pv,
    mark_range,
)


def test_full_resolution_survives_until_edit():
    im = Image.new("RGB", (65, 129), "white")
    im.putpixel((33, 60), (255, 0, 0))
    b = BytesIO()
    im.save(b, format="PNG")
    page = layout.Page.take(
        im.resize((32, 64)), [layout.Place((10, 20, 20, 40), 0, 0.0)]
    )
    seen = print_page.MeasuredPage(page.paper, page.words, page.places, None)
    data = pv.Sheet(
        b.getvalue(),
        pv.Field(im.size, (0, 0, *im.size), "complete", im.size, 0, 0),
        reading.take(seen),
        2,
    )
    attached = ph.take(data, None, None)
    assert attached.picture().tobytes() == data.stream.picture().tobytes()
    assert (
        reading.restore(attached.assets()).picture().tobytes()
        == attached.picture().tobytes()
    )
    assert ph.linked(reading.restore(attached.assets())) is None
    out = NS(
        glyphs=NS(ink=attached.glyphs),
        question=attached,
        page=attached,
        result=NS(answer=NS(raw=attached.glyphs)),
    )
    check = im.crop((20, 40, 41, 81)).convert("RGBA").tobytes()
    assert len(mark_range.layers(out)["page-source"]) == 1
    for k in ("page-source", "question-source"):
        mark = mark_range.part(out, k, 0, 1).glyphs.cells[0]
        assert mark.rgba == check
        assert ph.original(attached, (10, 20, 20, 40)).glyphs.cells == (mark,)
    edited = attached.replace(0, attached.glyphs.cells[0])
    assert ph.linked(edited) is None
    with pytest.raises(ValueError):
        ph.original(edited, (10, 20, 20, 40))


def test_camera_condition_and_budget(monkeypatch):
    model = NS(proc=None, lock=RLock(), detector=None)
    lens = print_page.Camera()
    seen = []

    def view(reader, raw, *, adaptive, budget):
        assert reader.camera is lens and reader.model is model and not adaptive
        seen.append(budget)
        return budget

    monkeypatch.setattr(pv, "view", view)
    monkeypatch.setattr(ph, "attach", lambda x: x)
    monkeypatch.setattr(ph.intake, "take", lambda *a, **kw: "ordinary")
    for size, large in [((8000, 10), False), ((8193, 10), True), ((2010, 4000), True)]:
        raw = BytesIO()
        Image.new("L", size, 243).save(raw, format="PNG")
        for page, amount in ((False, 384), (True, 768)):
            assert ph.take(raw.getvalue(), model, lens, page=page) == (
                amount if large else "ordinary"
            )
    assert seen == [384, 768] * 2
    with pytest.raises(ValueError):
        ph.take(b"bad", model, lens, page=True)
