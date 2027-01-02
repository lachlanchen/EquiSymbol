"""One optional interval extractor inside the regular local reader.

Keep both image planes and the indices in logical glyph order. Never
select a word, rewrite punctuation or search for a decoded substring.
"""

from pathlib import Path
from dataclasses import replace
from time import perf_counter

from equisymbol.field_studio import release
from equisymbol.field_studio.workspace import Workspace

# Terminal state file in the workstation's private model store.
STATE = "16b5517e7d611d453835676f5ead7ff4f4bab56dbb21ad84416eadc2efa084d5"


def attach(device, signature):
    from equisymbol.studio_ink import assets
    from .edges import Reader

    state = assets.tensors("mixed-intervals/read.safetensors", signature)
    layer = Reader()
    params = layer.state_dict()
    if state.keys() != params.keys() or any(
        v.dtype != params[k].dtype or v.shape != params[k].shape
        for k, v in state.items()
    ):
        raise ValueError("Wrong interval model")
    layer.load_state_dict(state, strict=True)
    return layer.eval().requires_grad_(False).to(device)


def response(raw, source, signature):
    from equisymbol.letter_parts import port
    from . import edges

    span = raw["interval"]
    a, b = span["start"], span["stop"]
    if not (
        raw["stop"] == "interval"
        and len(source) == raw["page_marks"]
        and span["count"] == edges.count(len(source))
        and 0 <= a < b <= len(source)
        and b - a <= edges.WINDOW
        and 0 <= span["runner_up"] <= span["probability"] <= 1
        and source.select(a, b).eqr == raw["packet"]
    ):
        raise ValueError("Answer addresses do not match the physical interval")
    answer = port.show_pair(raw["packet"], "interval", signature)
    # The file viewer may label a crop that the question model treats
    # only as a local shape. Preserve both readings in the record.
    stats = dict(
        bounds=[a, b],
        branch="span",
        parameters=signature,
        runs=raw["runs"],
        model_positions=raw["steps"],
        interval=span,
        reply_sha256=port.stamp(answer.eqr),
        citation_sha256=port.stamp(answer.eqr),
        reader_text=raw["text"],
        viewer_text=answer.text,
        writing=dict(stop="interval", intervals=[[a, b]], glyphs=b - a),
        status="answer",
    )
    return answer, stats


class Extractor:
    def __init__(self, studio, signature):
        from equisymbol.mixed_quotes import release as earlier
        from equisymbol.mixed_quotes.choice import Weight

        self.earlier = studio
        self.eye = Weight.load(earlier.ROOT / "script.npz", earlier.SCRIPT)
        self.signature = signature
        self.layer = None

    def submit(self, value, operation, question, *, layout):
        # The enclosing workspace holds the session lease.
        with self.earlier.app.base.lock:
            if (
                layout != "paragraph"
                or operation not in ("read", "answer")
                or (question is not None) != (operation == "answer")
            ):
                raise ValueError("Ask about a paragraph or inspect the original")
            return self.render(value, question)

    def render(self, value, question):
        from equisymbol.answer_runs.desk import Quotation
        from equisymbol.mixed_quotes import release as prior
        from equisymbol.mixed_quotes.studio import choose_camera
        from equisymbol.glyph_studio import illustrated
        from equisymbol.studio_ink import active, typeset
        from equisymbol.letter_parts import port
        from equisymbol.marked_paragraphs import page
        from . import reader

        start = perf_counter()
        app = self.earlier.app
        kind, prob = choose_camera(self.eye, value)
        field = illustrated.whole(app, value, kind)
        marks = field.stream
        if marks.eqr != field.doc.eqr:
            raise ValueError("The viewer lost a source mark")
        meta = dict(
            method="interval",
            layout="paragraph",
            reader=kind if field.detector else "glyphs",
            page_cells=len(marks),
            field_types=[field.label],
            picture=field.site,
            detector=page.DETECTOR if field.detector else None,
            script=prior.SCRIPT,
            script_score=prob,
            candidates=list(field.positions),
            input_sha256=port.stamp(marks.eqr),
            typing={"page": typeset.describe(field.logical, field.doc, True)},
        )
        if question is None:
            meta.update(
                operation="read",
                status="shown",
                reply_sha256=meta["input_sha256"],
                seconds=perf_counter() - start,
            )
            return Quotation(field.doc, None, field.doc, meta, None)
        how, score = choose_camera(self.eye, question)
        plain = typeset.typed(question)
        query = app.observe(question, how, plain)
        meta["field_types"].append(query.kind)
        meta["typing"]["question"] = typeset.describe(plain, query.doc, True)
        meta.update(
            operation="answer",
            question_picture=query.site,
            question_reader=how,
            question_score=score,
            question_sha256=port.stamp(query.doc.eqr),
        )
        pen, _ = self.earlier.restore()
        if self.layer is None:
            self.layer = attach(pen.net.output.device, self.signature)
        opened = perf_counter()
        data = reader.IntervalReader(pen, self.layer).read(marks.eqr, query.doc.eqr)
        doc, trace = response(data, marks, self.signature)
        finish = perf_counter()
        meta.update(trace)
        meta.update(
            temporary=active.SHARED,
            reader_update=app.base.update,
            reading_seconds=opened - start,
            writing_seconds=finish - opened,
            seconds=finish - start,
        )
        return Quotation(field.doc, query.doc, doc, meta, doc)


class Study(Workspace):
    paragraph_panel = Path(__file__).with_name("interval.js")

    def paragraph_reader(self, owner):
        return Extractor(owner, STATE)


def features():
    if not STATE:
        raise ValueError("No evaluated interval checkpoint in this build")
    return replace(release.ACTIVE, mixed=True)


def main(argv=None):
    from equisymbol.field_studio.__main__ import main as launch

    return launch(argv, features=features(), factory=Study)


if __name__ == "__main__":
    raise SystemExit(main())
