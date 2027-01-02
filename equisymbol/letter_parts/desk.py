"""An optional Latin print camera sharing the page writer and the quotation map."""

from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load
from equisymbol.answer_runs import desk as answering, decoder
from equisymbol.ink_translation.desk import Answer
from equisymbol.full_script import model, alphabet
from equisymbol.pictured_reading import desk as ordinary

from . import camera, eye, marks, port

ROOT = Path(__file__).resolve().parents[2]


def sensor():
    from .release import WEIGHT, PALETTE

    raw = (ROOT / ".local/stream-v1/letter-parts/parts.safetensors").read_bytes()
    if port.stamp(raw) != WEIGHT or marks.palette().signature() != PALETTE:
        raise ValueError("Check the letter reader installation")
    net = eye.Eye("parts")
    net.load_state_dict(load(raw), strict=True)
    if not all(torch.isfinite(t).all().item() for t in net.state_dict().values()):
        raise ValueError("Invalid letter reader checkpoint")
    return port.Port(camera.Camera(net), "letters", WEIGHT)


class Reader:
    # Use the same tasks object, lock, body, readout and stopping policy.
    ask = answering.Desk.ask

    def __init__(self, base):
        self.reader = sensor()
        self.lock = base.lock
        self.update = base.update
        self.tasks = base.tasks
        self.pen = None
        self.alphabet = None
        self.small = None
        if base.standard:
            original = base.standard.tape
            wide = marks.extend(original, base.larger.tape)
            extra = model.Extension.install(original, wide, base.standard.net)
            self.pen = decoder.Writer(wide, extra)
            self.alphabet = alphabet.manifest(original, wide)
            from .release import TILES

            if self.alphabet["tiles"] != TILES:
                raise ValueError("Check the letter writer table")
            self.small = len(original.ink.names)

    def extra(self, field):
        return sum(k >= self.small for k in self.pen.tape.observed(field.packet))

    def submit(self, page, operation, question=None):
        tick = perf_counter()
        field = self.reader.field(page)
        ask = self.reader.field(question) if question is not None else None
        read_done = perf_counter()
        if operation == "read" and ask is None:
            original = self.reader.read(field.packet)
            result = Answer(
                original,
                None,
                original,
                dict(
                    operation="read",
                    reader=self.reader.model,
                    camera_update=self.reader.patch,
                    page_cells=original.record["count"],
                    input_sha256=original.record["eqr_sha256"],
                    status="shown",
                    reply_sha256=original.record["eqr_sha256"],
                    reading_seconds=perf_counter() - tick,
                ),
            )
        elif operation == "answer" and ask is not None and self.pen:
            result = self.ask(field.packet, ask.packet)
            result.report["reading_seconds"] += read_done - tick
            result.report.update(
                requested_alphabet="letters",
                extended=True,
                additional=dict(page=self.extra(field), question=self.extra(ask)),
                actions=self.pen.tape.abc.count,
                shape_table=self.alphabet["tiles"],
            )
        else:
            raise ValueError("Choose Read only, or use the page writer and a question")
        info = result.report
        if info["input_sha256"] != port.stamp(field.packet):
            raise ValueError("Reading left the input stream")
        if ask and info["question_sha256"] != port.stamp(ask.packet):
            raise ValueError("Reading left the question stream")
        info.update(
            picture=field.site,
            picture_unlocated=False,
            layout="letters",
            question_picture=ask.site if ask else None,
            field_types=[field.kind] + ([ask.kind] if ask else []),
            layout_seconds=read_done - tick,
            seconds=perf_counter() - tick,
        )
        return result


class Desk(ordinary.Desk):
    """One entry point. Leave earlier cameras and translation untouched."""

    def __init__(self, engine):
        super().__init__(engine)
        self.letters = None

    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        reader=None,
        layout="rows",
        alphabet=None,
        **kwargs,
    ):
        if layout != "letters":
            return super().submit(
                page,
                operation,
                question,
                reader=reader,
                layout=layout,
                alphabet=alphabet,
                **kwargs,
            )
        if (
            reader not in (None, "page")
            or operation not in ("read", "answer")
            or kwargs.get("replace") is not None
        ):
            raise ValueError("Use the letter camera with the page writer or Read only")
        if alphabet is not None:
            raise ValueError("The letter camera uses the extended writing alphabet")
        with self.lock:
            if not self.letters:
                self.letters = Reader(self)
            return self.letters.submit(page, operation, question)


@contextmanager
def session(use_writer=True):
    if not use_writer:
        # No GPU or subprocess is needed to run the Latin camera on its own.
        from equisymbol.phrase_ink.desk import Desk as Shell

        torch.set_num_threads(1)
        yield Desk(Shell(None, None))
    else:
        from equisymbol.phrase_ink.cli import session as prior

        with prior(True) as engine:
            yield Desk(engine)
