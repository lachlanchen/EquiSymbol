"""One complete paragraph per request. The question carries no answer-format tag."""

from pathlib import Path
from time import perf_counter

from equisymbol.answer_runs.desk import Quotation, audit
from equisymbol.glyph_studio import illustrated
from equisymbol.letter_parts import camera, port
from equisymbol.marked_paragraphs import page
from equisymbol.paired_stream import PairedStrip
from equisymbol.studio_ink import active, desk, typeset, quote
from . import answer, script, release


def choose_camera(weight, value):
    if desk.kind(value) != "image":
        return "rows", None
    if isinstance(value, Path):
        if not 0 < value.stat().st_size <= port.MAX:
            raise ValueError("Use an image up to 16 MiB")
        value = value.read_bytes()
    raster = camera.picture(value)
    route, score = script.select(weight, raster)
    return ("letters" if route == "latin" else "strokes"), score


class Paragraph:
    """Wrap a single studio. No task selection based on the wording of a question."""

    def __init__(self, studio):
        self.earlier = studio
        self.app = studio.app
        self.digest = studio.digest
        self.eye, self.weight = release.weights()

    def submit(
        self,
        value,
        operation,
        question=None,
        *,
        layout="paragraph",
        temporary=False,
        progress=None,
    ):
        if layout != "paragraph":
            return self.earlier.submit(
                value,
                operation,
                question,
                layout=layout,
                temporary=temporary,
                progress=progress,
            )
        if operation not in ("read", "answer") or (operation == "answer") != (
            question is not None
        ):
            raise ValueError("Read a paragraph or ask about it")
        with self.app.base.lock:
            return self.read(value, question)

    def read(self, value, question):
        t = perf_counter()
        reader, score = choose_camera(self.eye, value)
        field = illustrated.whole(self.app, value, reader)
        source = field.stream
        q = None
        query_reader = query_score = None
        if question is not None:
            query_reader, query_score = choose_camera(self.eye, question)
            q = self.app.observe(question, query_reader, typeset.typed(question))
        loc = field.positions
        info = dict(
            operation="answer" if q else "read",
            layout="paragraph",
            method="mixed",
            page_cells=len(source),
            field_types=[field.label] + ([q.kind] if q else []),
            reader=reader if field.detector else "glyphs",
            script_score=score,
            script=release.SCRIPT,
            question_reader=query_reader,
            question_score=query_score,
            picture=field.site,
            question_picture=q.site if q else None,
            input_sha256=port.stamp(source.eqr),
            question_sha256=port.stamp(q.doc.eqr) if q else None,
            candidates=list(loc),
            detector=page.DETECTOR if field.detector else None,
            candidate_source="detected" if field.detector else "unnamed_same_pixels",
            typing=dict(
                page=typeset.describe(field.logical, field.doc, True),
                question=typeset.describe(typeset.typed(question), q.doc, True)
                if q
                else None,
            ),
        )
        if q is None:
            info.update(
                reply_sha256=info["input_sha256"],
                status="shown",
                seconds=perf_counter() - t,
            )
            return Quotation(field.doc, None, field.doc, info, None)
        pen, _ = self.earlier.restore()
        asked = PairedStrip.loads(q.doc.eqr)
        ready = perf_counter()
        measured = answer.answer(pen, source, asked, loc)
        route = measured.decide(self.weight)
        k = route["index"]
        raw = measured.result(source, loc, route)
        f = measured.frame
        if k is None:
            reply, citation, hits = quote.verify(source, f, raw)
            evidence = audit(f.tape, raw, hits)
            branch = "write"
            info["register"] = raw["register"]
        else:
            reply = port.show_pair(raw["packet"], "writer", release.CHOICE)
            citation = port.show_pair(raw["quote"], "citation", None)
            if (
                source.select(*raw["interval"]).eqr != citation.eqr
                or reply.eqr != citation.eqr
            ):
                raise ValueError("No physical evidence for the returned drawing")
            evidence = dict(
                stop=raw["stop"],
                glyphs=1,
                intervals=[raw["interval"]],
                index=loc[k],
                action=measured.request.actions[k],
            )
            branch = "select"
        end = perf_counter()
        info.update(
            parameters=release.CHOICE,
            temporary=active.SHARED,
            reader_update=self.app.base.update,
            reading_seconds=ready - t,
            writing_seconds=end - ready,
            seconds=end - t,
            model_positions=len(f.example.line),
            status=raw["status"],
            bounds=raw["interval"],
            writing=evidence,
            branch=branch,
            scores=route,
            ordinary_only=measured.reason,
            barriers=f.example.blocked(),
            citation_sha256=port.stamp(citation.eqr) if citation else None,
            reply_sha256=port.stamp(reply.eqr) if reply else None,
        )
        return Quotation(field.doc, q.doc, reply, info, citation)
