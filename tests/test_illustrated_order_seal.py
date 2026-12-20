"""Transport and evaluation fixtures contain neither the book nor a held request."""

from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from PIL import Image, ImageDraw
import pytest
import torch

from research.illustrated_order import seal
from equisymbol.visual_dialogue import shape_names

p = seal.run
o = seal.model


class Small:
    def read(self, image, x, y):
        return shape_names.Reading("Z", 1.0, 0.0, False, 17, 20, 1)


def test_replay(monkeypatch):
    torch.manual_seed(37)
    torch.set_num_threads(1)

    def graphic(i):
        im = Image.new("RGB", (21, 22), "white")
        ImageDraw.Draw(im).line((i, 1, i + 4, 17), fill="black", width=3)
        return o.Glyph.from_image(im)

    table = p.v.Table(
        "Z",
        tuple(
            p.v.Slot("x", s, graphic(i), ({},))
            for i, s in enumerate(("one", "two", "three", "four"))
        ),
    )
    opts = dict(
        clear=table,
        move=table.rotated(),
        empty=p.v.Table("Z", table.rows[:1]),
        shorter=p.v.Table("Z", table.rows[:3]),
        blind=table,
    )
    monkeypatch.setattr(p.library, "read_page", lambda book, title: (table, "opened"))
    monkeypatch.setattr(p.records, "supplied", lambda book, row: opts)
    question = dict(text="Test Z.", serif=False, damage=0)
    photo = p.ink.snapshot(question["text"])
    question["question"] = p.ink.visual_hash(photo)
    where = o.f.Where(28.0, 38.0, 0.8, 0.6)
    box, g = o.f.extract(photo, where.x, where.y)
    abc = Small()
    found = o.Question(
        o.subject.Point(where, box, g, abc.read(photo, 0, 0)), (0.1, 0.2, 0.7)
    )
    reader = p.ui.Reader(o.Caption().eval(), o.Direction().eval(), abc, {})
    monkeypatch.setattr(reader, "interpret", lambda request: found)
    baseline = dict(
        title=dict(record=dict(valid=True, text="Z")),
        status="opened",
        question=question["question"],
        views={},
    )
    for key, t in dict(actual=table, **opts).items():
        ids = [1, len(t.rows), 1]
        baseline["views"][key] = dict(
            input=p.ledger.summary(t, key == "blind"),
            answer=dict(
                marks=[t.rows[i - 1].ink.digest for i in ids], actions=ids, stop="cap"
            ),
        )
    out = BytesIO()
    with ZipFile(out, "w") as z:
        archive = p.Archive(z)
        record = p.request(reader, None, question, baseline, baseline, opts, archive)
        archive.finish()
    original = p.c.orjson.loads(p.c.orjson.dumps(record))
    with ZipFile(out) as z:
        archive = p.Archive(z, replay=True)
        counts = Counter()
        seal.replay(
            None,
            dict(questions=[question]),
            [original],
            [baseline],
            abc,
            archive,
            counts,
        )
        assert counts["questions"] == counts["open"] == counts["empty"] == 1
        assert archive.finish() >= 2
        assert original["conditional"]["shorter"]["permuted"]["stop"] == "cap"
        original["conditional"]["empty"]["permuted"]["marks"].pop()
        with pytest.raises(ValueError):
            seal.replay(
                None,
                dict(questions=[question]),
                [original],
                [baseline],
                abc,
                archive,
                counts,
            )


def test_model_accepts_separate_input_types():
    torch.manual_seed(13)
    reader = p.ui.Reader(o.Caption().eval(), o.Direction().eval(), Small(), {})
    text = "Find Z."
    stream = p.ink.typeset(text)
    payload = p.Carrier.make(p.lexicon(), stream)
    assert reader.interpret(text).record() == reader.interpret(stream).record()
    assert reader.interpret(text).record() == reader.interpret(payload).record()
