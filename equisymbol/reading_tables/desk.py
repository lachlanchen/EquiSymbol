"""Ask for one complete cell. Reuse the same local camera and the original glyphs."""

from pathlib import Path
from time import perf_counter

from equisymbol.field_studio.workspace import Workspace as Existing
from equisymbol.answer_runs.desk import Quotation
from equisymbol.studio_ink.strip import interval
from equisymbol.studio_ink.desk import kind
from equisymbol.letter_parts import port
from equisymbol.paired_stream import PairedStrip
from . import stream, identity
from .extent import Edges
from .centres import correct
from .selector import Binding

FORMS = Path(".local/stream-v1/reading-tables/forms.npz")
PROJECTION = "cd5de2bd8d324083e50eab42efcca23c25f8538681e04224c397693f3fe3657c"


def answer(grid, question, net):
    """Return a direct two-plane quotation or an explicit refusal."""
    source = grid.doc
    q = question
    data = dict(
        operation="answer" if q is not None else "read",
        layout="table",
        method="table",
        reader="cells",
        picture=grid.picture,
        input_sha256=port.stamp(source.eqr),
        table=dict(dimensions=[len(grid.rows), len(grid.rows[0])], geometry=grid.trace),
        page_cells=source.record["count"],
        question_sha256=port.stamp(q.eqr) if q is not None else None,
        barriers=dict(
            page=source.text.count(identity.GAP),
            question=q.text.count(identity.GAP) if q else 0,
        ),
    )
    if not q:
        data.update(status="shown", reply_sha256=data["input_sha256"])
        return Quotation(source, None, source, data, None)
    result, anonymous = identity.choose(net, grid, q)
    data["table"].update(
        index=result.address,
        decision=result.reason,
        anonymous=anonymous,
        **result.witness,
    )
    hit = result.interval(grid)
    if hit is None:
        data.update(
            status="declined", bounds=None, writing=dict(intervals=[], stop="declined")
        )
        return Quotation(source, q, None, data, None)
    reply = interval(source.eqr, *hit)
    if reply.text != grid.get(*result.address).text or PairedStrip.loads(
        reply.eqr
    ) != PairedStrip.loads(source.eqr).select(*hit):
        raise ValueError("The answer must occupy exactly one cell")
    data.update(
        status="complete",
        bounds=hit,
        writing=dict(intervals=[hit], stop="complete"),
        citation_sha256=port.stamp(reply.eqr),
        reply_sha256=port.stamp(reply.eqr),
    )
    return Quotation(source, q, reply, data, reply)


class TableDesk(Existing):
    """The only retained page is the most recent photographed table in this local process."""

    def __init__(self, ready, features, *, model=None, projection=FORMS):
        super().__init__(ready, features)
        self.version = model
        self.weights = None
        self.projection = projection
        self.references = None
        self.last = None

    def grid(self, eye, value, optics):
        image = stream.picture(value)
        if image is None:
            return stream.obtain(None, value), False
        signature = (image.size, port.stamp(image.tobytes()), optics)
        if self.last is not None and self.last[0] == signature:
            return self.last[1], True
        self.last = None
        out, raw = stream.arrange(eye, image)
        if optics:
            if self.references is None:
                self.references = Edges.load(self.projection, PROJECTION)
            out = correct(out, raw, self.references)
        self.last = signature, out
        return out, False

    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        layout="rows",
        temporary=False,
        ordinal=0,
    ):
        if layout not in ("table", "table-raw"):
            return super().submit(
                page,
                operation,
                question,
                layout=layout,
                temporary=temporary,
                ordinal=ordinal,
            )
        if (
            temporary is not False
            or ordinal != 0
            or operation not in ("read", "answer")
            or (question is not None) != (operation == "answer")
        ):
            raise ValueError("Read a grid or ask one question about it")
        with self.ready.lock:
            started = perf_counter()
            if self.ready.closed:
                raise RuntimeError("The studio has closed")
            questions = question is not None
            camera = kind(page) == "image" or (questions and kind(question) == "image")
            if camera:
                self.ready.open(False)
            eye = self.ready.app.app.base.reader if camera else None
            if questions and self.weights is None:
                self.weights = Binding.load(expected=self.version)
            loaded = perf_counter()
            grid, hit = self.grid(eye, page, layout == "table")
            read = perf_counter()
            q = stream.question(eye, question) if questions else None
            result = answer(grid, q, self.weights)
            ended = perf_counter()
            result.report.update(
                path="table",
                layout=layout,
                writer_loaded=self.ready.large,
                reused_image=hit,
                loading_seconds=loaded - started,
                reading_seconds=read - loaded,
                seconds=ended - loaded,
                total_with_load=ended - started,
                field_types=[kind(page)] + ([kind(question)] if questions else []),
            )
            return result

    def close(self):
        super().close()
        self.last = None
        self.weights = None
        self.references = None


def factory(ready, features):
    from equisymbol.first_pass.studio import session

    if ready.app is not None or ready.closed:
        raise RuntimeError("Expected a new local session")
    ready.factory = session
    return TableDesk(ready, features)
