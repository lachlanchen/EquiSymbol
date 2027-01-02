"""A question may ask for an unnamed mark in a continuous paragraph.

Every illustration has a stream index. A model decision addresses an occurrence,
even when two occurrences have identical pixels. No artificial EOS is recorded.
"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from equisymbol.answer_runs.desk import Quotation
from equisymbol.letter_parts import port
from equisymbol.marked_paragraphs import measure, page, sight
from equisymbol.paired_stream import PairedStrip
from equisymbol.studio_ink import active, assets, desk, typeset

LAYOUTS = {"artlatin": "letters", "arthan": "strokes"}


def implicit_positions(stream):
    """Unlabelled cells with identical planes, even in a saved single track."""
    return tuple(
        j
        for j, (a, b) in enumerate(
            zip(stream.original.cells, stream.reading.cells, strict=True)
        )
        if a == b and port.meaning(b) is None
    )


@dataclass
class Field:
    doc: object
    stream: PairedStrip
    positions: tuple
    site: dict | None
    label: str
    logical: str | None
    detector: bool


def whole(app, value, camera):
    kind = desk.kind(value)
    literal = typeset.typed(value)
    if kind == "image":
        if isinstance(value, Path):
            if not 0 < value.stat().st_size <= port.MAX:
                raise ValueError("Use a picture up to 16 MiB")
            value = value.read_bytes()
        seen = page.inspect(app.sensor(camera), value)
        stream = seen.stream
        data = stream.eqr
        if PairedStrip.loads(data) != stream:
            raise ValueError("Cannot reopen the illustrated page")
        positions = seen.entries
        doc = port.show_pair(data, seen.camera, page.DETECTOR)
        return Field(doc, stream, positions, seen.site(data), kind, literal, True)
    # A stream or literal needs no optical weights. The writer is restored separately.
    read = app.observe(value, "rows", literal)
    stream = PairedStrip.loads(read.doc.eqr)
    return Field(
        read.doc, stream, implicit_positions(stream), read.site, kind, literal, False
    )


class Studio:
    """Explicit one-mark task alongside the ordinary quotation and writers."""

    def __init__(self, app, digest):
        self.app = app
        self.digest = digest
        self._measure = None

    def submit(
        self,
        value,
        operation,
        question=None,
        *,
        layout="rows",
        temporary=False,
        progress=None,
    ):
        if layout not in LAYOUTS:
            return self.app.submit(
                value,
                operation,
                question,
                layout=layout,
                temporary=temporary,
                progress=progress,
            )
        if not self.digest:
            raise ValueError("Drawing selection is unavailable in this installation")
        if operation not in ("read", "answer") or (operation == "answer") != (
            question is not None
        ):
            raise ValueError("Read an illustrated page or ask for a single drawing")
        if not isinstance(temporary, bool):
            raise TypeError("Use a boolean for temporary addressing")
        with self.app.base.lock:
            return self.select(value, question, layout)

    def restore(self):
        parent = self.app
        tasks = parent.base.tasks
        if not tasks:
            raise ValueError("This session can read but cannot write")
        tasks.select("reader")
        if self._measure is None:
            self._measure = measure.Measure.load(
                "pair", assets.HERE / "marked-paragraphs" / "pair.npz", self.digest
            )
        # Use the identical extended alphabet for both kinds of surrounding print.
        parent.sensor("letters")
        if "letters" not in parent.quoter.pens:
            if parent.quoter.table is None:
                parent.quoter.table = assets.regular(parent.base.standard)
            parent.quoter.pens["letters"] = assets.attach(
                parent.base.letters.pen, parent.quoter.table
            )
        return parent.quoter.pens["letters"], self._measure

    def select(self, value, question, layout):
        start = perf_counter()
        camera = LAYOUTS[layout]
        src = whole(self.app, value, camera)
        typed = typeset.typed(question)
        q = (
            self.app.observe(
                question, camera if desk.kind(question) == "image" else "rows", typed
            )
            if question is not None
            else None
        )
        entries = src.positions
        info = dict(
            operation="answer" if q else "read",
            method="drawing",
            status="declined" if q else "shown",
            reader=camera if src.detector else "glyphs",
            layout=layout,
            page_cells=len(src.stream),
            field_types=[src.label] + ([q.kind] if q else []),
            picture=src.site,
            question_picture=q.site if q else None,
            temporary=active.SHARED if q else None,
            input_sha256=port.stamp(src.doc.eqr),
            reply_sha256=None,
            question_sha256=port.stamp(q.doc.eqr) if q else None,
            candidates=list(entries),
            detector=page.DETECTOR if src.detector else None,
            candidate_source="detected" if src.detector else "unnamed_same_pixels",
            typing=dict(
                page=typeset.describe(src.logical, src.doc, True),
                question=typeset.describe(typed, q.doc, True) if q else None,
            ),
        )
        if not q or not entries:
            if q:
                info.update(
                    reason="no_drawing", writing=dict(stop="no_drawing", intervals=[])
                )
            else:
                info.update(reply_sha256=info["input_sha256"])
            info.update(seconds=perf_counter() - start)
            return Quotation(
                src.doc, q.doc if q else None, None if q else src.doc, info, None
            )
        if len(entries) > 12:
            raise ValueError(
                "Use a shorter paragraph with up to twelve possible drawings"
            )
        pen, scorer = self.restore()
        query = PairedStrip.loads(q.doc.eqr)
        sample = sight.Request.from_packet(pen.book, src.stream, query, entries)
        sample.verify(pen.book, src.stream, query, entries)
        ready = perf_counter()
        (observation,) = sight.observe(pen.net, [sample])
        decision = measure.choice(scorer.scores(observation))
        index = decision["index"]
        chosen = entries[index]
        output = measure.return_glyph(src.stream, entries, index)
        reply = port.show_pair(output, "writer", self.digest)
        proof = port.show_pair(
            src.stream.select(chosen, chosen + 1).eqr, "citation", None
        )
        if output != proof.eqr or reply.record["count"] != 1:
            raise ValueError("The drawing and source citation differ")
        done = perf_counter()
        interval = [chosen, chosen + 1]
        digest = port.stamp(output)
        info.update(
            status="answer",
            bounds=interval,
            parameters=self.digest,
            reader_update=self.app.base.update,
            reading_seconds=ready - start,
            writing_seconds=done - ready,
            seconds=done - start,
            model_positions=len(sample.ids),
            reply_sha256=digest,
            citation_sha256=digest,
            writing=dict(
                stop="single_selection",
                intervals=[interval],
                glyphs=1,
                action=sample.actions[index],
                index=chosen,
                sites=sample.sites,
                occurrences=sample.actions,
                decision=decision,
            ),
        )
        return Quotation(src.doc, q.doc, reply, info, proof)
