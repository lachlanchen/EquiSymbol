"""Independent interval, physical ink and article-pair checks."""

from copy import deepcopy
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pytest
from PIL import Image
from equisymbol.visual_dialogue.reading_edition import printed
from equisymbol.visible_reply import Carrier
from radial.stream_folio import Folio, Glyph, png
from radial.ilm.tokens import lexicon
from research.glyph_measure import grade, check, study as s, write, seal


def test_charge_one_entire_article():
    table = {}
    for name in s.ALL:
        for form in s.FORMS:
            series = []
            for i in range(14):
                ok = form == "grid" or (i < 6 and name.startswith("flow")) or i == 11
                series.append(
                    dict(
                        hit=int(ok),
                        first=int(ok),
                        support=1,
                        article=i // 2,
                        question=i,
                        complete=True,
                        literal=0,
                        transcription=0,
                        stop="complete",
                        ordered=0.5,
                        mapped=1,
                        orphan=0,
                        extra=0,
                        count=1,
                        x_abs=0.5,
                        y_abs=0,
                        present=1,
                        first_marks=1,
                        visible=1,
                        cells=1,
                        unmapped=0,
                        duplicates=0,
                        valid=1,
                        seconds=0.008,
                        frame=0.004,
                    )
                )
            table[name + "/" + form] = series
    m = grade.paired(table)
    assert (
        m["decision_counts"]["flow/four"] == 3
        and m["decision_counts"]["older/four"] == 0
    )
    assert m["paired"]["flow-density"]["four"]["gains"] == 3
    result = {"panels": {"repeated": m, "additional": deepcopy(m)}}
    result["eligibility"] = grade.eligibility(
        result["panels"], dict(verified=True, grids=14, identical_grid=14)
    )
    check.check_release(result, True)
    matrix = {
        (p, k): [(v["hit"], v["first"], v["ordered"], v["support"]) for v in items]
        for k, items in table.items()
        for p in result["panels"]
    }
    assert check.recount(result, matrix) == 2 * 5 * len(grade.CONTRASTS)
    result["panels"]["additional"]["paired"]["flow-point"]["four"]["mean"] = 1
    with pytest.raises(AssertionError):
        check.recount(result, matrix)


def test_same_sha_cannot_replace_cropped_pixels():
    a = np.random.default_rng(733).integers(256, size=(27, 73, 3), dtype=np.uint8)
    raw = Image.fromarray(a)
    source = [[0, 0, 20, 27], [20, 0, 45, 27], [45, 0, 73, 27]]
    ink = Folio(tuple(Glyph.from_image(raw.crop(k)) for k in source[1:]))
    pic, positions = printed(Carrier.make(lexicon(), ink))
    files = {"answer.png": pic, "answer.eqg": Carrier.make(lexicon(), ink).payload}
    payload = BytesIO()
    with ZipFile(payload, "w") as z:
        addresses = {k: s.cmrc.s.add(z, set(), v) for k, v in files.items()}
    r = dict(
        source=source,
        boxes=source[1:],
        interval=[1, 3],
        answer_boxes=positions,
        files=addresses,
        hashes=addresses,
        complete=True,
        seconds=0.01,
        frame=0.001,
        model=0.005,
        delivery=0.002,
        status="complete",
        stop="complete",
    )
    assert seal.valid(raw, r, files) == 2
    page = check.rgba(png(raw))
    with ZipFile(payload) as z:
        assert check.pixels(z, page, r) == 2
        page[0, 20, 1] ^= 33
        with pytest.raises(AssertionError):
            check.pixels(z, page, r)


def test_order_and_displacement():
    assert all(
        [write.cycle(j)[i] for j in range(8)].count(k) == 1
        for i in range(8)
        for k in s.ALL
    )
    bounds = [[10, 0, 19, 10], [19, 0, 28, 10]]
    sent = [[9, 0, 18, 10], [10, 0, 19, 10], [29, 0, 31, 10]]
    measure = grade.align("松林", bounds, {"source": sent})
    assert measure == dict(orphan=1, extra=1, count=3, mapped=2, x_abs=1.0, y_abs=0.0)
