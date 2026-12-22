"""Check the open channel, glyph equivalence and independent aggregation without evaluation material."""

import json
import numpy as np
import pytest
import torch
from radial.ilm.tokens import vocabulary
from radial.stream_folio import png
from equisymbol import quote_visually as public
from equisymbol.visual_dialogue import ink, reading, layout
from research.visual_quotation import emit, recount, result as g, service


def test_user_book(tmp_path):
    marks = emit.bits()
    (tmp_path / "new.png").write_bytes(png(marks[0].original()))
    index = tmp_path / "pages.json"
    index.write_text(
        json.dumps(
            {
                "word": [
                    {"label": "Drawing", "image": "new.png"},
                    {"label": "Gloss", "text": "a word"},
                ]
            }
        )
    )
    rows, names = public.context(book=index)
    assert set(names) == {"word"}
    with rows as book:
        assert book("absent") is None and book("word").rows[0].ink == marks[0]
        assert book("word").rows[1].reading == "a word"
    index.write_text(json.dumps({"a": [{"label": "Drawing", "image": "../new.png"}]}))
    with public.custom(index)[0] as book, pytest.raises(ValueError):
        book("a")


def test_equivalence(tmp_path):
    t = "What does the printed form of 言 look like?"
    inp = public.input_stream("text", t)
    q = inp.picture()
    assert ink.visual_hash(q) == ink.visual_hash(ink.snapshot(t))
    (tmp_path / "ask.eqg").write_bytes(inp.assets()["glyphs.eqg"])
    for x in (
        public.input_stream("glyphs", tmp_path / "ask.eqg"),
        public.input_stream(
            "tokens", dict(vocabulary="native", ids=vocabulary().encode(t))
        ),
    ):
        assert ink.visual_hash(x.picture()) == ink.visual_hash(q)
    alphabet = public.names_for(["a", "甲", "乙"])
    assert set(alphabet.names) >= {"甲", "乙"}
    figure = layout.Page.take(q.convert("RGB"), (layout.Place((2, 3, 10, 20), 0, 0.7),))
    assert reading.take(figure).picture().tobytes() == q.convert("RGB").tobytes()


def test_binary_precedence(tmp_path):
    torch.set_num_threads(1)
    text = "one word"
    page = public.input_stream("text", text)
    it = public.quote.visual_subject.Opening("word", "letters", (), (), ())

    class Reader:
        def answer(self, book, question):
            d = public.quote.address([1, 0])
            sheet = public.quote.Sheet.print(book("word"))
            return public.quote.Answer(it, sheet, d, sheet.reply(d))

    d = tmp_path / "book.json"
    d.write_text(
        json.dumps(
            {
                "word": [
                    {"label": "Test", "text": "sample"},
                    {"label": "Gloss", "text": "possible"},
                ]
            }
        )
    )
    with public.context(book=d)[0] as book:
        answer = public.ask(Reader(), book, page)
        record = json.loads(json.dumps(answer.record))
        public.save(answer, tmp_path / "out")
        assert answer.record["source_reading"] == "sample"
        assert (
            reading.opaque(answer.files["answer.eqg"]).cells[0]
            == book("word").rows[0].ink
        )
        expected = dict(
            stop="complete",
            ink=book("word").rows[0].ink.digest,
            box=record["box"],
            page=record["page"],
            scores=[1, 0],
            position=0,
            files={k: v for k, v in record["files"].items() if k.startswith("answer.")},
        )
        service.match(
            record,
            expected,
            dict(openings={"interval": record["opening"]}, question=record["request"]),
        )
        with pytest.raises(ValueError):
            public.save(answer, tmp_path / "out")


def test_paired_intervals():
    random = np.random.default_rng(192)
    fake = {}
    reports = {}
    for cohort in ("original", "further"):
        modes = sorted(set(x for p in g.contrasts(cohort) for x in p))
        trials = []
        for index in range(128):
            pool = g.GROUPS[index % 2]
            by = fake[cohort, pool, index] = {}
            for q in (0, 1):
                for v in ("picture", "typed"):
                    hits = {x: bool(random.integers(2)) for x in modes}
                    by[v, q] = hits
                    trials.append(
                        dict(
                            pool=pool,
                            ordinal=index,
                            hits=hits,
                            index=q,
                            view=v,
                            language="en",
                            scores={},
                        )
                    )
        reports[cohort] = g.summary(cohort, trials, g.samples())
    counts = recount.check_statistics(fake, reports)
    assert counts["intervals"] == 162
