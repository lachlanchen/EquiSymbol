from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from equisymbol.visual_dialogue import (
    binding_eyes as v,
    binding_readout as choose,
    word_binding as w,
    ink,
)
from research.word_binding import seal, emit, study as s, source
from research.glyph_reentry.emit import Bank


def test_saturation():
    for n in (1, 4, 96):
        b = np.arange(n, dtype=float)
        a = np.zeros((4, n))
        a[:, 0] = 100.0
        e = np.zeros((4, n, n))
        parts = (b, a, e)
        score, _, after = choose.intervention(parts)
        np.testing.assert_allclose(score, b)
        np.testing.assert_allclose(
            after[:, 0], score + 4.0 * (np.log(n) - 100.0), atol=1.0e-10
        )
        d = choose.detail(parts, n - 1)
        assert d["changed"] == [] and d["most_influential"] == 0
        seal.recalc(parts, score.copy(), d)


def test_closure():
    img = Image.new("RGB", (80, 35), "yellow")
    boxes = np.array([[2, 3, 15, 33], [20, 5, 70, 27], [25, 28, 43, 32]])
    prob = np.array([0.97, 0.70, 0.23])
    rng = np.random.default_rng(8)

    def words(n):
        return (rng.normal(size=(n, v.VISUAL)) * 0.03).astype(np.float16)

    sheet = v.Sheet(
        img.size,
        boxes,
        prob,
        v.geometry(img, boxes, prob),
        words(3),
        np.zeros((3, 16), np.uint8),
    )
    src = dict(
        ordinal=0,
        id=18,
        rgb=ink.visual_hash(img),
        size=list(img.size),
        print="x",
        donor=1,
        question="Where does the bus go?",
    )
    donor = dict(id=26, question="What comes after the number?", print="y", rgb="z")
    item = dict(
        ordinal=0,
        id=18,
        rgb=src["rgb"],
        size=src["size"],
        boxes=boxes.tolist(),
        confidence=prob.tolist(),
        paths=sheet.spell.tolist(),
        queries={},
        views={},
    )
    batches = {}
    for view, row in zip(s.VIEWS[:2], (src, donor)):
        image = source.picture(row)
        _, r, n = v.windows(image)
        batches[view] = choose.request(sheet, v.Inquiry(words(len(r)), r, n), "cpu")
        item["queries"][view] = dict(
            id=row["id"], picture=ink.visual_hash(image), boxes=r, count=n
        )
    batches["erased"] = choose.erase(batches["intact"])
    models = {k: w.Choice().eval() for k in s.CONDITIONS}
    raw = BytesIO()
    fd = BytesIO()
    with ZipFile(raw, "w") as zipout:
        bank = Bank(zipout)
        for view in s.VIEWS:
            item["views"][view] = emit.decide(
                models, sheet, batches[view], img, bank, fd
            )
    fd.seek(0)
    with ZipFile(raw) as z:
        tally, drift = seal.audit(img, src, [src, donor], item, fd, z, {})
        assert tally["decisions"] == 24 and drift < 0.0002 and not fd.read(1)
