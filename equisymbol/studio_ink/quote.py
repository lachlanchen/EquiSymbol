"""Read from the two proposed pictures. Return both generated and observed ink."""

from time import perf_counter

from equisymbol.answer_runs import decoder, desk
from equisymbol.answer_runs.tape import BARRIER
from equisymbol.letter_parts.port import show_pair
from equisymbol.paired_stream import PairedStrip
from . import active, assets


def verify(source, frame, answer):
    """Require real agreement at the recorded locations, even for unnamed cells."""
    recipe = [v["action"] for v in answer["decisions"]]
    hits = frame.locate(recipe)
    data = answer["packet"]
    ref = answer["quote"]
    first = list(hits[0]) if hits else None
    if len(hits) != answer["matches"] or first != answer["interval"]:
        raise ValueError("Cannot recover the selected locations")
    if data is None:
        if (
            ref is not None
            or hits
            or answer["glyphs"]
            or answer["status"] != "declined"
            or answer["stop"] != "eos"
        ):
            raise ValueError("Inconsistent empty response")
        return None, None, hits
    if not hits or not ref:
        raise ValueError("An answer needs a source interval")
    tape = frame.tape
    original = PairedStrip.loads(source.eqr)
    chosen = PairedStrip.loads(ref)
    generated = PairedStrip.loads(data)
    if (
        generated.original != generated.reading
        or generated.reading != chosen.reading
        or len(generated) != answer["glyphs"]
    ):
        raise ValueError("The written ink differs from the selected reading")
    if original.select(*first) != chosen:
        raise ValueError("Original pixels differ at the first address")
    if any(original.reading.cells[a:b] != generated.reading.cells for a, b in hits):
        raise ValueError("Another address does not contain these same written glyphs")
    visible = tuple(tape.observed(data))
    expected = tuple(k for action in recipe if action for k in tape.abc.paths[action])
    if (
        BARRIER in visible
        or visible != expected
        or visible != tuple(tape.observed(ref))
    ):
        raise ValueError("Cannot reproduce the writer's decisions from its answer")
    output = show_pair(data, "writer", None)
    proof = show_pair(ref, "citation", None)
    if output.text != proof.text:
        raise ValueError("Conflicting spellings for the same pixels")
    return output, proof, hits


def unsupported(pen, p, q):
    return any(BARRIER in pen.tape.observed(field.eqr) for field in (p, q))


class Quoter:
    def __init__(self, base):
        self.base = base
        self.table = None
        self.pens = {}

    def select(self, src, query, letters, temporary):
        base = self.base
        fixed = letters.pen if letters else base.standard
        name = "letters" if letters else "standard"
        if not fixed:
            raise ValueError("The page writer needs the language model")
        if not letters and unsupported(fixed, src, query):
            fixed = base.larger
            name = "expanded"
        if temporary and unsupported(fixed, src, query):
            if name not in self.pens:
                if self.table is None:
                    self.table = assets.regular(base.standard)
                self.pens[name] = assets.attach(fixed, self.table)
            pen = self.pens[name]
            return name, pen, pen.see(src.eqr, query.eqr)
        return name, fixed, decoder.Frames.see(fixed.tape, src.eqr, query.eqr)

    def answer(self, src, query, letters, temporary):
        started = perf_counter()
        name, pen, frame = self.select(src, query, letters, temporary)
        tape, ex = frame.tape, frame.example
        if any(
            not any(k >= 2 and tape.ink.names[k].strip() for k in cells)
            for cells in (ex.page, ex.question)
        ):
            raise ValueError("A field has no readable ink. Check its proposed reading.")
        base = self.base
        base.tasks.select("reader")
        ready = perf_counter()
        local = hasattr(tape, "physical")
        raw = pen.batch([frame])[0] if local else pen.batch([frame], "page")[0]
        done = perf_counter()
        reply, proof, hits = verify(src, frame, raw)
        report = dict(
            operation="answer",
            method="page",
            parameters=base.update,
            table=name,
            temporary=active.SHARED if local else None,
            register=raw.get("register"),
            groups=[ex.left, ex.right],
            barriers=ex.blocked(),
            model_positions=len(ex.line),
            bounds=raw["interval"],
            status=raw["status"],
            writing=desk.audit(tape, raw, hits),
            reading_seconds=ready - started,
            writing_seconds=done - ready,
            citation_sha256=decoder.digest(raw["quote"]),
            question_sha256=decoder.digest(query.eqr),
            question_cells=len(ex.question),
            actions=pen.book.offset + len(tape.physical) if local else tape.abc.count,
        )
        return desk.Quotation(src, query, reply, report, proof)
