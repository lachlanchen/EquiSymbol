from research.surprising_ink import score_subjects as s, readback
from itertools import product
import numpy as np
from equisymbol.visual_dialogue import shape_names


def test_bootstrap_failure_and_retained():
    rows = []
    for i, lang, p, r in product(range(64), s.LANG, (True, False), (False, True)):
        q = dict(
            id=str(i),
            ordinal=i,
            language=lang,
            reverse=r,
            present=p,
            title="人" if p else "火",
            wording="问",
            serif=False,
            form=i % 16,
            captioned="visible",
        )
        page = dict(
            name=q["title"],
            status="opened" if p else "missing",
            reply=dict(marks=["image"], stop="stop", sheet="visible") if p else None,
        )
        assigned = {
            name: {"name": q["title"] if name == "meaning" else None}
            for name in s.t.METHODS
        }
        output = dict(
            arms=assigned,
            pages=[page, dict(name=None, status="unreadable", reply=None)],
            line=dict(accepts=True, cells=[dict(name="问")]),
            direction=dict(reverse=r),
        )
        rows.append(s.grade(q, output, ["image"] if p else []))
    result = s.totals(rows)
    assert result["joint"]["meaning"]["all_eight"] == 64
    assert s.assess(result)["recommend"]
    result["pooled"]["arms"]["meaning"]["false_picture"] = 13
    assert not s.assess(result)["recommend"]


def test_recover_matched_physical_cell():
    import pytest

    sentence = "秋天的公园里有很多游客。"
    page = s.t.ink.snapshot(sentence, damage=2)
    data = list(shape_names.printed(sorted(set(sentence))))
    chars, faces, tiles = zip(*data, strict=True)
    book = shape_names.Alphabet.make(chars, np.array(faces), np.stack(tiles))
    camera = s.t.q.Camera(book, "cpu")
    chosen = camera.read(page)
    where = {(ch, bool(faces[k])): k for k, ch in enumerate(chars)}
    stored = chosen.record()
    returned = readback.read_line(page, stored, book, where)
    assert returned == chosen
    stored["cells"][0]["box"] = (0, 0, 1, 1)
    with pytest.raises(ValueError):
        readback.read_line(page, stored, book, where)
