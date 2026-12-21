"""Independent whole-frontier calculation plus a lossless, public I/O test."""

from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
import pytest
from PIL import Image
from radial.stream_folio import Glyph, png
from test_diagram_coupling_emit import Alphabet, plane, small
from equisymbol.visual_dialogue import catalogue_law as law, reading, layout
from research.pictured_catalogue import emit, audit
from research.pictured_catalogue.emit import m, c, ink


def test_full_queue():
    idx = law.Inventory(
        ["a", "aaa", "aa", "abca", "abd", "b", "bab"],
        [b"a", b"b", b"c", b"d", b"ab", b"aa", b"ba", b"bc", b"aaa"],
        [10, 12],
    )
    audit_index = audit.HeapReader(idx)
    for seed in range(15):
        rng = np.random.default_rng(seed)
        seen = {}

        def values(h):
            if h not in seen:
                seen[h] = np.zeros(14) if seed == 0 else rng.normal(size=14) * 3
            return seen[h]

        for budget in (0, 1, 2, 5, 16):
            result = idx.decide(values, budget=budget).record()
            audit_index.verify(result, seen)
            with pytest.raises(AssertionError):
                audit_index.verify(dict(result, remaining="-9"), seen)


def test_logit_codec():
    for n, kind in [(1.0, "bf"), (1.0056, "float")]:
        x = np.full((151936,), n, dtype="f")
        fd = BytesIO()
        row = emit.logit(fd, x)
        assert row["dtype"] == kind
        fd.seek(0)
        assert np.array_equal(x, emit.unpack(fd, row))
        fd.seek(0)
        with pytest.raises(ValueError):
            emit.unpack(fd, dict(row, sha256="wrong"))


def test_both_instruments_and_all_returns(tmp_path, monkeypatch):
    monkeypatch.setattr(m.prompt.Plane, "prepare", staticmethod(plane))
    picture = Image.new("RGB", (384, 90), "wheat")
    raw = png(picture)
    request = reading.take(layout.Page.take(picture, ()))
    case = dict(id="fixture", png=c.digest(raw), rgb=ink.visual_hash(picture))
    names = ["本", "末", "木"]
    reader = SimpleNamespace(
        net=small(),
        proc=SimpleNamespace(tokenizer=Alphabet()),
        inspect=lambda x: request,
    )
    cat = SimpleNamespace(
        book=None,
        allowed=set(names),
        caption=m.chronology.restore(),
        inventory=m.index(names),
    )

    def turn(book, allowed, name):
        if name not in allowed:
            return None, "no_title"
        return m.volume.Table(
            name,
            tuple(
                m.volume.Slot(
                    field,
                    m.volume.STAGES[field],
                    Glyph.from_image(Image.new("RGB", (64, 63), color)),
                    (),
                )
                for field, color in zip(
                    ("oracle", "bronze", "seal"), ("red", "green", "blue"), strict=True
                )
            ),
        ), "opened"

    monkeypatch.setattr(m, "turn", turn)
    fd = BytesIO()
    target = tmp_path / "drawings.zip"
    with ZipFile(target, "x") as z:
        save = emit.Store(z)
        row = emit.run(reader, cat, raw, case, fd, save.put)
        c.rows(tmp_path / "answers.gz", [row])
    (restored,) = c.consume(tmp_path / "answers.gz", c.sha(tmp_path / "answers.gz"))
    fd.seek(0)
    with ZipFile(target) as z:
        replay = audit.VerifyInk(z)
        _, calls, outputs = audit.check_row(
            cat,
            audit.HeapReader(cat.inventory),
            m.marks(reader.proc),
            case,
            raw,
            restored,
            fd,
            replay.put,
        )
        replay.verify(len(save.seen))
        assert calls > 0 and outputs >= 4 and fd.read(1) == b""
    with pytest.raises(ValueError):
        audit.check_row(cat, None, None, case, b"fake", restored, None, None)
