"""Boundaries of the visual quotation reader without a fitted model or a test book."""

from copy import deepcopy
from zipfile import ZipFile
import numpy as np
import pytest
from PIL import Image
import torch
from equisymbol.visual_dialogue import ink, visual_quotation as q, volume, glance
from research.visual_quotation import emit, seal, result


def table():
    a, b = emit.bits()
    return volume.Table(
        "trial",
        (
            volume.Slot("early", "First appearance", a, ({"field": "early"},)),
            volume.Slot("late", "Last appearance", b, ({"field": "late"},)),
            volume.Slot(
                "gloss",
                "Gloss",
                q.Glyph.from_image(volume.strip("a strip")),
                ({"field": "gloss"},),
                "a strip",
            ),
        ),
    )


def test_locations():
    d = q.address([0, 1, 1])
    assert (
        d.address == 1
        and d.emit(tuple(range(3))) == 1
        and d.emit(("a", "b", "a")) == "b"
    )
    assert q.address([]).emit(()) is None
    with pytest.raises(ValueError):
        q.address([np.nan])
    with pytest.raises(ValueError):
        d.emit([0])
    assert q.printed(Image.new("RGB", (411, 39), "white")) is None


def test_panel_exchange(tmp_path):
    torch.manual_seed(8)
    torch.set_num_threads(1)
    m = q.Reader(None, None, glance.Glance().eval())
    t = table()
    query = ink.snapshot("What did the earliest sign look like?")
    with ZipFile(tmp_path / "o.zip", "w") as z:
        rec = emit.turn(m, query, t, emit.Archive(z), verify=emit.bits())
    with ZipFile(tmp_path / "o.zip") as z:
        used = set()
        rec = seal.c.orjson.loads(seal.c.orjson.dumps(rec))

        def read(f):
            return seal.unpack(z, f, used)

        assert seal.check_answer(rec, t, read) and used == set(z.namelist())
        assert seal.check_code(rec, t, emit.bits()) == 2
        with pytest.raises(AssertionError):
            seal.check_answer(dict(rec, ink="x"), t, read)
        corrupt = deepcopy(rec)
        corrupt["probe"]["bits"][1][1] = "wrong"
        with pytest.raises(AssertionError):
            seal.check_code(corrupt, t, emit.bits())


def test_exact():
    t = table()
    g = t.rows[2]
    frame = (ink.visual_hash(t.render()[0]), t)
    r = dict(
        stop="complete", position=2, page=frame[0], ink=g.ink.digest, scores=[1, 2, 3]
    )
    target = dict(
        field=g.field, address=g.addresses[0], text=g.reading, ink=g.ink.digest
    )
    assert result.describe(r, frame, target)["correct"]
    assert not result.describe(r, frame, dict(target, address={}))["correct"]
    assert not result.describe(dict(r, page="miss"), frame, target)["correct"]
    assert not result.describe(dict(r, ink="miss"), frame, target)["correct"]
    assert not result.describe(dict(stop="layout", page=frame[0]), frame, target)[
        "correct"
    ]


def test_family():
    ix = result.samples()
    assert ix.shape == (2, 10000, 64)
    p = np.ones((64, 3))
    p[:, 0] = -0.25
    p[:, 1] = 0
    stats = result.compare(p, ix[0])
    assert [d["bounds"][0] for d in stats.values()] == [-0.25, 0, 1]
