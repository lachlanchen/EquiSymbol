"""The overlap measures and page bootstrap must not use the number of questions as the page weight."""

from contextlib import ExitStack
from io import BytesIO
from zipfile import ZipFile
import json

import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol import find_field, form_reader as reader, form_ink as ink, form_queries as q
from radial.stream_folio import Folio
from research.form_queries import data as d, emit, grade


def test_region_metrics():
    b = [2, 1, 10, 5]
    assert grade.stats([2, 1, 6, 5], b) == dict(hit=1, coverage=0.5, iou=0.5, center=0)
    assert grade.stats([6, 1, 10, 5], b)["center"] == 1
    assert grade.stats(None, b)["iou"] == 0
    assert grade.stats([4, 2, 8, 4], b)["hit"] == 0
    assert grade.stats(b, b) == dict(hit=1, coverage=1.0, iou=1.0, center=1)


def item(lang, face, page, good):
    key = dict(grade.stats([0, 0, 2, 2], [0, 0, 2, 2]))
    miss = grade.stats(None, [0, 0, 2, 2])
    return dict(
        language=lang,
        id=page,
        face=face,
        key_available=1,
        answer_available=1,
        both_available=1,
        novel=True,
        different=True,
        complex=True,
        exchange=True,
        grades=dict(
            marginal=key if good else miss, key=key, empty=miss, exchange=miss, right=miss, single=key
        ),
    )


def test_equal_pages_and_languages():
    rows = [item(k, f, p, p == 0) for k in d.ALL for f in ink.TYPE for p in (0, 0, 0, 1)]
    group = grade.report(rows, 100)
    assert not group["aggregation"]
    for r in group["prints"].values():
        assert r["groups"]["all"]["full"]["equal"]["scores"]["marginal_hit"] == 0.5
        assert r["groups"]["all"]["full"]["languages"]["en"]["raw"]["marginal"] == 3
    assert grade.report(rows[:-8], 20)["useful"] == grade.report(rows, 20)["useful"]
    assert not grade.report(rows[8:], 20)["useful"]
    assert grade.report([x for x in rows if x["id"] == 0], 10)["useful"]
    assert not grade.report([dict(x, exchange=False) for x in rows if x["id"] == 0], 10)["useful"]


def test_original_stream_and_rank(tmp_path):
    torch.manual_seed(2)
    torch.set_num_threads(1)
    model = reader.Reader(q.Reader())
    im = Image.fromarray(np.random.default_rng(128).integers(0, 256, size=(150, 166, 3), dtype=np.uint8))
    name = "Quantity"
    query = ink.print_name(name)
    stream = Folio((ink.Glyph.from_image(ink.picture(query)),))
    row = dict(id=13, source="test", queries=[dict(pictures={k: d.digest(query) for k in ink.TYPE})])
    with ExitStack() as stack:
        z = stack.enter_context(ZipFile(BytesIO(), "w"))
        out = stack.enter_context(ZipFile(BytesIO(), "w"))
        d.insert(z, d.digest(query), query)
        replies = emit.consult(model, im, row["queries"], z, out)
        record = dict(id=13, source="test", **replies)
        sealed = json.loads(json.dumps(record))
        used = set()
        _, success, missing = grade.replay(sealed, row, im, out, used)
        assert success == 3 and missing == 0 and used == set(out.namelist())
        state = model.open(im)
        first, second, third = state.ask_many([name, query, stream])
        assert first.address == second.address == third.address
        assert first.position == tuple(sealed["replies"][0]["position"])
        where = tmp_path / "reply"
        find_field.export(first, where)
        assert (
            Folio.read((where / "stream.png").read_bytes()).cells[0].rgba
            == im.crop(first.position).convert("RGBA").tobytes()
        )
        with pytest.raises(FileExistsError):
            find_field.export(first, where)
        sealed["replies"][0]["paths"] = [0.0] * 192
        with pytest.raises(AssertionError):
            grade.replay(sealed, row, im, out, set())
