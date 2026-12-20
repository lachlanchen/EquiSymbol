"""Use an open book as a temporary visual alphabet in a conversation.

All inputs cross the ordinary anonymous glyph interface first. A successful
drawing sequence can be attached as the page of the next question. The title,
dates and credits belong to the inspector and never enter that sequence.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic
import json

from radial.stream_folio import Glyph, png
from . import chronology as order, exchange, ink, intention, reading, volume

RECORDS = volume.BASE / "evidence/stream-v1/reading-intention"
POLICIES = volume.BASE / ".local/stream-v1/reading-intention/policy"
ARMS = ("photo", "meaning")


def selected(report, operation):
    if operation not in ("auto", "explicit"):
        raise ValueError("Use automatic reading or ask explicitly for drawings")
    table = report["criteria"][operation]
    arm = table["candidate"]
    if arm not in ARMS:
        raise ValueError("No evaluated reader passed this comparison")
    row = table["arms"][arm]
    checks = row["conditions"]
    if not row["passed"] or not checks or not all(checks.values()):
        raise ValueError("Incomplete qualification of drawing answers")
    return arm


def document(name, digest):
    return json.loads(order.checked(RECORDS / (name + ".json"), digest))


def check_reader(active, recorded, fit):
    keys = ("model", "source", "revision", "base", "adapter", "detector")
    if any(active[k] != recorded[k] for k in keys) or (
        active["base"] != fit["base"]
        or active["revision"] != fit["revision"]
        or fit["threshold"] != intention.THRESHOLD
    ):
        raise ValueError("The visual reader differs from the one evaluated")


@dataclass(frozen=True)
class Drawing:
    """One observation, one optional sequence and an independent source trail."""

    question: reading.Input
    outcome: order.Outcome
    seconds: float
    operation: str

    @property
    def glyphs(self):
        sequence = self.outcome.result
        return None if sequence is None else sequence.packet

    def export(self):
        observed = self.outcome
        seq = observed.result
        image = self.question.picture()
        assets = {"question.png": png(image)}
        assets.update(
            {"question/" + key: raw for key, raw in self.question.assets().items()}
        )
        record = dict(
            version="drawing/1",
            operation=self.operation,
            visual=ink.visual_hash(image),
            seconds=self.seconds,
            decision=observed.decision.record(),
            status=observed.state,
            stop=None,
            rows=[],
            proposed=order.key(observed.title),
        )
        if observed.point is not None and observed.point.crop is not None:
            assets["focus.png"] = png(observed.point.crop.original())
        if seq is not None:
            table = observed.table
            if (
                observed.state != "opened"
                or table is None
                or order.key(observed.title) is None
            ):
                raise ValueError("No opened entry for this answer")
            actual = reading.opaque(seq.packet.payload)
            if (
                actual != seq.packet.ink
                or tuple(map(table.receive, actual.cells)) != seq.rows
                or seq.rows != seq.sheet.order(observed.decision.reverse)
            ):
                raise ValueError("The returned marks disagree with the visual decision")
            assets["answer.eqg"] = seq.packet.payload
            assets["answer.png"] = exchange.preview(actual)
            assets["entry.png"] = png(seq.page)
            record.update(
                stop="stop",
                sheet=ink.visual_hash(seq.page),
                title=table.title,
                scores=seq.sheet.values,
                marks=seq.trace()["marks"],
            )
            for n, (i, cell) in enumerate(zip(seq.rows, actual.cells, strict=True)):
                box = seq.boxes[i - 1]
                if cell != Glyph.from_image(seq.page.crop(box)):
                    raise ValueError(
                        "An answer mark differs from the printed rectangle"
                    )
                orig = f"originals/{n}.png"
                assets[orig] = png(cell.original())
                position = table.rows[i - 1]
                record["rows"].append(
                    dict(
                        row=i,
                        box=box,
                        label=position.label,
                        glyph=cell.digest,
                        original=orig,
                        credits=position.addresses,
                    )
                )
        elif observed.table is not None or observed.state == "opened":
            raise ValueError("The drawing stream is absent")
        record["files"] = {
            name: sha256(raw).hexdigest() for name, raw in assets.items()
        }
        return record, assets


class Forms:
    """One policy on one shared model. Returning None preserves ordinary writing."""

    def __init__(self, reader, operation, arm, interpreter):
        if (
            reader.books is None
            or interpreter.books is not reader.books
            or reader.model is not reader.books.model
        ):
            raise ValueError("Use one active visual reader with a book collection")
        if operation not in ("auto", "explicit") or arm not in ARMS:
            raise ValueError("Incorrect operation or policy")
        self.reader = reader
        self.operation = operation
        self.arm = arm
        self.interpreter = interpreter

    @classmethod
    def evaluate(cls, reader, result_digest, operation):
        """Restore the winner of the family study for the browser regression."""
        result = document("result", result_digest)
        arm = selected(result, operation)
        frozen = document("freeze", result["freeze"])
        chosen = document("routing", frozen["routing"])
        fit = document("fit", chosen["fit"])
        check_reader(reader.model.about, chosen["writer"]["writer"], fit)
        for module in ("intention", "chronology", "visual_order", "ink"):
            f = f"equisymbol/visual_dialogue/{module}.py"
            order.checked(volume.BASE / f, chosen["bindings"][f])
        head = intention.Intent.restore(
            POLICIES / (arm + ".safetensors"), fit["models"][arm]["weights"]
        )
        return cls(
            reader,
            operation,
            arm,
            order.Interpreter(reader.books, head, order.restore()),
        )

    def interpret(self, value):
        """Input may be a question, tokens, a previous carrier, EQG ink or an image."""
        start = monotonic()
        with self.reader.model.lock:
            q = self.reader.ingest(value)
            observed = self.interpreter.ask(
                q.picture(), explicit=self.operation == "explicit"
            )
            if observed.state == "ordinary":
                if self.operation != "auto":
                    raise ValueError("Explicit operation requires a visual decision")
                return None
            return Drawing(q, observed, monotonic() - start, self.operation)
