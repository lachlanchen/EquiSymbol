from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image
from research.receipt_transfer import grade, check, emit, seal
from equisymbol.visual_dialogue import receipt_transfer as api


def form(text="RM 11.00"):
    v = np.zeros(125 + 24 * 44, np.float32)
    v[2 * 25 + 2] = 9.0
    row = v[125:].reshape(24, 44)[1]
    row[:4] = (0.17, 0.1, 0.72, 0.85)
    row[4 : 4 + 2 * len(text) : 2] = [api.ALPHABET.index(x) + 1 for x in text]
    page = Image.new("RGB", (351, 40), "white")
    product = api.Printer().form(page, v)
    mem = BytesIO()
    with ZipFile(mem, "x") as z:
        rec = emit.writer.record(
            z, set(), "set", (dict(seconds=2.0, decode_s=0.1), product, page)
        )
    return page, rec, mem


def test_quoted_amount_and_crop():
    img, rec, mem = form()
    assert rec["fields"][2]["value"] == "RM 11.00"
    with ZipFile(mem) as z:
        stats = seal.validate(rec, api.ALPHABET, img, z, set())
        assert stats["witnesses"] == stats["complete"] == 1 and stats["absent"] == 4
        img.putpixel((120, 10), (0, 0, 0))
        with pytest.raises(AssertionError):
            seal.validate(rec, api.ALPHABET, img, z, set())


def test_position_is_not_a_spelling():
    img, rec, mem = form("")
    with ZipFile(mem) as z:
        assert seal.validate(rec, api.ALPHABET, img, z, set())["incomplete"] == 1
    assert not rec["fields"][2]["value"]
    assert check.matched(1, [[0, 0, 20, 10]], [[0, 0, 10, 10]])
    assert not check.matched(1, [[0, 0, 21, 10]], [[0, 0, 10, 10]])


def test_denominators():
    rows = []
    cases = []
    for j, (vendor, h) in enumerate([("y", 0), ("x", 1), ("x", 1)]):
        ref = dict(value="3", numeric=True, box=None, available=[])
        methods = {}
        group = {}
        for k in emit.SYSTEMS:
            target = int(h if k == "set" else not h)
            scores = grade.vendor_score(
                dict(site=1, value="3" if target else "2", status="complete"),
                [[0, 0, 2, 2]],
                ref,
            )
            methods[k] = dict(**scores, seconds=0.1, decode=0.018)
            group[k] = {
                i: (scores[i], int(i in ("exact", "plain_exact")))
                for i in ("exact", "plain_exact", "located", "single_exact")
            }
        rows.append(
            dict(
                split="vendors",
                index=j,
                vendor=vendor,
                single=0,
                plain=1,
                same=0,
                labelled=1,
                arms=methods,
            )
        )
        cases.append((vendor, group))
    out = grade.report(rows)
    assert out["differences"]["outside"]["exact"]["delta"] == pytest.approx(1 / 3)
    assert out["differences"]["outside"]["vendor_mean"]["delta"] == 0
    assert check.recount(out, cases)[0]["intervals"] == 9
