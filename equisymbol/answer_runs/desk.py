"""Inspect the exact original ink behind the writing of one shared body."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

from safetensors.torch import load_file

from equisymbol.ink_translation.desk import Answer
from equisymbol.paired_stream import PairedStrip
from equisymbol.phrase_ink import desk as base, runtime
from .decoder import Frames, Writer, digest
from .tape import Tape, checked, rotary, DIRECTORY, TOKEN


@dataclass(frozen=True)
class Quotation(Answer):
    citation: object | None

    def save(self, path):
        super().save(path)
        if self.citation is not None:
            self.citation.save(Path(path) / "citation")


class Tasks:
    """One body. Keep a small independent host copy of each task update."""

    def __init__(self, net, reading):
        self.net = net
        self.deltas = {
            "translation": {k: x.clone() for k, x in net.delta_state().items()},
            "reader": reading,
        }
        self.current = "translation"

    def select(self, name):
        state = self.deltas[name]
        if self.current != name:
            # A restore can fail midway. Never keep the previous task marker
            # after even a partial copy.
            self.current = None
            self.net.load_delta(state)
            self.current = name
        self.net.enable(True)


def back(eye, packet):
    if packet is None:
        return None
    result = eye.read(packet)
    if PairedStrip.loads(result.eqr) != PairedStrip.loads(packet):
        raise ValueError("The glyph stream changed during reopening")
    return result


def recover(eye, ink, source, answer):
    """Reopen the writer's own ink, then the independent photographic evidence."""
    reply = back(eye, answer["packet"])
    quote = back(eye, answer["quote"])
    if not reply:
        if (
            quote
            or answer["status"] != "declined"
            or answer["matches"]
            or answer["interval"] is not None
        ):
            raise ValueError("Unexpected empty answer")
        return None, None
    if reply.text != answer["text"] or not quote or answer["matches"] < 1:
        raise ValueError("Missing evidence for the written answer")
    chosen = PairedStrip.loads(source.eqr).select(*answer["interval"])
    if (
        chosen != PairedStrip.loads(quote.eqr)
        or chosen.reading.fingerprint
        != PairedStrip.loads(reply.eqr).reading.fingerprint
        or quote.text != reply.text
        or tuple(ink.observed(quote.eqr)) != tuple(ink.observed(reply.eqr))
    ):
        raise ValueError("Answer or citation disagrees with its page")
    return reply, quote


def surface(tape, k):
    if not k:
        return ""
    return "".join(tape.ink.names[v] for v in tape.abc.paths[k])


def audit(tape, answer, hits):
    """Log conditional choices separately from the unconstrained probabilities."""
    return dict(
        stop=answer["stop"],
        decision=answer["status"],
        matches=answer["matches"],
        intervals=hits,
        glyphs=answer["glyphs"],
        generated_sha256=digest(answer["packet"]),
        source_cut_sha256=digest(answer["quote"]),
        steps=[
            dict(
                **v,
                written=surface(tape, v["action"]),
                unconstrained=surface(tape, v["free"]),
            )
            for v in answer["decisions"]
        ],
    )


class Desk(base.Desk):
    """All routes enter through the same camera and two-layer packet parser.

    'page' runs the question adapter. 'small' runs the original CPU selector,
    even if it proposes a span below its support cut. No second-try fallback.
    """

    def __init__(self, original):
        super().__init__(original.reader, original.writer)
        self.lock = RLock()
        self.pen = self.tasks = None
        self.update = None
        if self.writer is not None:
            from .release import READING

            weights = runtime.require(
                runtime.ASSETS / "answer-runs/residual.safetensors", READING
            )
            net = rotary(self.writer.net)
            self.tasks = Tasks(net, load_file(str(weights), device="cpu"))
            tape = Tape(
                self.writer.abc,
                self.writer.ink,
                checked(DIRECTORY / "tokenizer.json", TOKEN),
            )
            self.pen = Writer(tape, net)
            self.update = READING

    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        multiple=True,
        replace=None,
        progress=None,
        reader=None,
    ):
        method = "page" if reader is None else reader
        if method not in ("small", "page") or (
            reader is not None and operation != "answer"
        ):
            raise ValueError("Select a reader only when asking a question")
        with self.lock:
            if operation == "answer" and method == "page":
                if replace is not None or base._REPLACE.get() is not None:
                    raise ValueError("Substitutions are for translation")
                if self.pen is None or not self.tasks:
                    raise ValueError("The page writer has not been loaded")
                if question is None:
                    raise ValueError("Add a question")
                return self.ask(page, question)
            if operation == "translate":
                if not self.writer:
                    raise ValueError("The translator has not been loaded")
                self.tasks.select("translation")
            result = super().submit(
                page,
                operation,
                question,
                multiple=multiple,
                replace=replace,
                progress=progress,
            )
            if operation == "answer":
                result.report.update(method="small")
            if operation == "translate":
                result.report.update(method="translation", parameters=self.writer.sha)
            return result

    def ask(self, page, question):
        entered = perf_counter()
        original = self.reader.read(page)
        q = self.reader.read(question)
        tape = self.pen.tape
        frames = Frames.see(tape, original.eqr, q.eqr)
        ex = frames.example
        for mark_set in (ex.page, ex.question):
            if not any(k >= 2 and tape.ink.names[k].strip() for k in mark_set):
                raise ValueError(
                    "A field has no readable ink. Inspect it with Read only."
                )
        ready = perf_counter()
        self.tasks.select("reader")
        ans = self.pen.batch([frames], "page")[0]
        wrote = perf_counter()
        reply, quote = recover(self.reader, tape, original, ans)
        intervals = frames.locate(x["action"] for x in ans["decisions"])
        if len(intervals) != ans["matches"] or (
            intervals and list(intervals[0]) != ans["interval"]
        ):
            raise ValueError("The answer positions cannot be reconstructed")
        report = dict(
            operation="answer",
            method="page",
            reader=self.reader.model,
            camera_update=self.reader.patch,
            parameters=self.update,
            input_sha256=digest(original.eqr),
            question_sha256=digest(q.eqr),
            page_cells=len(ex.page),
            question_cells=len(ex.question),
            barriers=ex.blocked(),
            groups=[ex.left, ex.right],
            model_positions=len(ex.line),
            reading_seconds=ready - entered,
            writing_seconds=wrote - ready,
            reply_sha256=digest(reply.eqr) if reply else None,
            citation_sha256=digest(quote.eqr) if quote else None,
            bounds=ans["interval"],
            status=ans["status"],
            writing=audit(tape, ans, intervals),
        )
        report["seconds"] = perf_counter() - entered
        return Quotation(original, q, reply, report, quote)


@contextmanager
def session(use_writer=True):
    from equisymbol.phrase_ink.cli import session as prior

    with prior(use_writer) as original:
        yield Desk(original)
