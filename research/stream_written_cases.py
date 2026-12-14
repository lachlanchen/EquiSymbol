"""Materialize visual requests, never answer labels, for the conditional writer."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from radial import write_glyphs as app
from radial.stream_written_page import Page, interpret
from radial.stream_folio import Folio
from radial.stream_selection_base import lexicon
from research import stream_reply_roster as catalog, stream_dialogue_inputs as books
from research import enroll_stream_written_transfer as transfer
from research.stream_legend import sha, read
from research.stream_exam_kit import load_rows

POLICY = transfer.PUBLIC.parent / "free-generation.md"
RULE = "bbd7214bf4ff454896ebb26fac0a0a88bdf929647fbfca8ac2defec89a08b24a"
EXAMS = "000cb567e79794fe71b2ca89e5270b9ab7d961d01bafe2431b988ceb43b61319"
SUITES = ("exam", "questions", "illustrated", "search", "transfer")
PUBLIC = POLICY.parent / "generation"
FOLDER = transfer.PRIVATE.parent / "generation"
CODE = (
    "research/stream_written_cases.py",
    "research/emit_stream_written_answers.py",
    "radial/stream_written_cache.py",
    "radial/stream_written_log.py",
    "radial/stream_written_page.py",
    "radial/stream_visible_steps.py",
    "radial/stream_visible_reply.py",
    "radial/stream_page_fill.py",
    "radial/stream_picture_check.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_ink_sheet.py",
    "radial/stream_reading_pixels.py",
    "radial/stream_typebank.py",
    "radial/write_glyphs.py",
    "radial/stream_dialogue_binding.py",
    "radial/stream_release.py",
    "research/stream_exam_kit.py",
    "research/stream_reply_roster.py",
    "research/stream_runtime.py",
)


@dataclass(frozen=True)
class Question:
    uid: str
    limit: int
    page: Page | None
    length: int

    def __post_init__(self):
        if (
            not self.uid
            or not self.limit
            or (self.length > 4096) != (self.page is None)
            or self.page is not None
            and self.length != len(self.page.positions)
        ):
            raise ValueError("Wrong capacity for this question")


def bindings(transfer_pin):
    if (
        not __debug__
        or sha(POLICY) != RULE
        or sha(catalog.ROSTER) != EXAMS
        or sha(books.SOURCE) != transfer.SHEETS
    ):
        raise ValueError("Check registration or original source")
    transfer.requests(transfer_pin)
    manifest = read(catalog.ROSTER)
    if sha(catalog.RAW_STIMULI) != manifest["questions"]:
        raise ValueError("Changed typed prompts")
    return dict(
        exams=EXAMS,
        original=manifest["questions"],
        illustrations=transfer.SHEETS,
        transfer=transfer_pin,
        reading=app.LIBRARY,
        protocol=RULE,
        code={p: sha(p) for p in CODE},
    )


def exam_rows():
    if sha(catalog.ROSTER) != EXAMS:
        raise ValueError("Expected original enrollment")
    h = read(catalog.ROSTER)
    records = list(load_rows(catalog.RAW_STIMULI, h["questions"]))
    assert len(records) == h["total"] == 6976 and len(set(r["id"] for r in records)) == len(records)
    assert not any("answers" in r for r in records)
    for name, entry in h["sets"].items():
        rows = [r["id"] for r in records if r["task"] == name]
        assert len(rows) == entry["count"] and catalog.digest(rows) == entry["ids"]
    return records


def page_for(uid, limit, question, context=None):
    n = len(question) + 4 + (0 if context is None else len(context) + 2)
    p = None if n > 4096 else Page.query(question, passage=context)
    return Question(uid, limit, p, n)


def same_ink(questions, article, row):
    return [q.fingerprint for q in questions] == row["questions"] and [
        p.fingerprint for p in article
    ] == row["pages"]


class Sources:
    def __init__(self, joint=None):
        self.joint = joint or lexicon()[1]
        self.typed = lru_cache(maxsize=16384)(lambda c: self.joint.alphabet.spelling.cell(c).anonymous())
        self.recall = lru_cache(maxsize=6)(
            lambda blob: transfer.restore(self.joint, books.FOLDER, blob).strip_labels()
        )

    def paper(self, text):
        return Folio(tuple(self.typed(c) for c in text))

    def exams(self, split):
        for prompt in exam_rows():
            task = prompt["task"]
            if split:
                if task != "mlqa":
                    continue
                q = self.paper(prompt["question"])
                p = self.paper(prompt["source"])
                yield page_for(str(prompt["id"]), 48, q, p)
            else:
                yield page_for(str(prompt["id"]), catalog.CAPS[task], self.paper(prompt["text"]))

    def illustrations(self, search):
        _, asks, rows = books.projections(transfer.SHEETS)
        assert len(asks) == 1024 and len(rows) == 3072
        for record in rows:
            if search and record["layout"] != "intact":
                continue
            i = record["example"]
            user = self.recall(record["packet"])
            if user != self.paper(asks[i]["question"]):
                raise ValueError("Question is not displayed verbatim")
            if search:
                yield page_for(str(i), 128, user)
                continue
            doc = self.recall(record["article"])
            width = len(doc) + len(user) + 6
            page = app.illustrated(user, doc, self.joint) if width <= 4096 else None
            yield Question(str(i) + "/" + record["layout"], 128, page, width)

    def transfers(self, transfer_pin):
        rows, manifest = transfer.requests(transfer_pin)
        for source, data in zip(rows, manifest["cases"], strict=True):
            qs, images = transfer.images(self.joint, source)
            if not same_ink(qs, images, data):
                raise ValueError("Changed visual condition")
            for side, q in enumerate(qs):
                white = Folio((transfer.BLANK,) * len(q))
                for tag, p in zip(transfer.TILES, images, strict=True):
                    for erase, asked in enumerate((q, white)):
                        uid = f'{data["rank"]}/{side}/{tag}/{erase}'
                        yield page_for(uid, 48, asked, p)

    def cases(self, suite, transfer_pin):
        if suite in ("exam", "questions"):
            return self.exams(suite == "questions")
        if suite in ("illustrated", "search"):
            return self.illustrations(suite == "search")
        if suite == "transfer":
            return self.transfers(transfer_pin)
        raise ValueError("Unknown collection")

    def retrieve(self, query, answer, reader, shelf):
        if not answer.lookup:
            return dict(status="no_request"), None
        visual = interpret(answer, reader, known=self.joint.known)
        fields = app.title(answer, visual)
        if not fields:
            return dict(status="unreadable"), None
        # Use exactly the application's input construction and the same markers.
        page, source, details = app.requested(
            query.page, answer, visual, query.page.cells, self.joint, shelf, illustrate=True
        )
        if source is None:
            return dict(status=details["status"], fields=list(fields)), None
        decision = dict(
            fields=list(fields),
            record=details["record"],
            source=source.fingerprint,
            status=details["status"],
        )
        if page is None:
            return decision, None
        assert len(page.positions) == len(query.page.cells) + len(source) + 6
        return decision, Question(query.uid, 128, page, len(page.positions))
