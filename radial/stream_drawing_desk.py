"""An optional physical route in the existing illustrated reader and dialogue."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from time import perf_counter

from .stream_book_camera import Plate
from .stream_example_bank import Learner, Bank, one
from .stream_drawing_book import Book
from .stream_drawing_dialogue import Library
from .stream_folio import Folio, png
from .stream_tape import Tape
from .stream_studio import pack_page
from .stream_mixed_writer import Offset


@dataclass(frozen=True)
class Link:
    release: str
    book: Book | None
    learner: Learner
    readers: dict
    refusal: object | None = None

    @classmethod
    def attach(cls, agent, writers, pin, *, examples_only=False, refusal=None):
        if refusal is not None:
            from .stream_keep_drawing import measured

            refusal = measured(pin, refusal)
        if examples_only:
            return cls(pin, None, Learner.load(pin), {}, refusal)
        native = writers.get("reference")
        other = writers.get("glyph-chat")
        if native is None:
            raise ValueError("Add the illustrated writer for physical document reading")
        book = Book.load(agent.model.shelf, pin)
        attached = {"reference": Library(book, native)}
        if other is not None and other.arm in ("small", "direct"):
            attached["glyph-chat"] = Library(book, other, kind=other.arm)
        return cls(pin, book, Learner.load(pin), attached, refusal)

    def about(self):
        return dict(
            release=self.release,
            global_parameters=sum(p.numel() for p in self.book.eye.parameters()) if self.book else 0,
            example_parameters=sum(p.numel() for p in self.learner.eye.parameters()),
            classes=len(self.book.documents) if self.book else 0,
            cutoff=self.book.threshold if self.book else None,
            local_cutoff=self.learner.threshold,
            uses=list(self.readers),
            refusal=self.refusal is not None,
        )


def whole(joint, raw):
    if isinstance(raw, Tape):
        raw = joint.read(raw).cells
    if isinstance(raw, Folio):
        if len(raw) != 1 or joint.known(raw.cells[0]) is not None:
            return None
        try:
            return one(raw)
        except ValueError:
            return None
    if not isinstance(raw, bytes):
        return None
    try:
        return one(raw, joint)
    except ValueError:
        return None


def consult(desk, obj, raw, q):
    # A firm transcription is never attached to the source pixels. Leave
    # the ordinary document reader in charge of pages and multi-cell inputs.
    link = desk.signs
    mode = obj.get("route")
    if (
        link is None
        or mode not in link.readers
        or q.question is None
        or obj.get("values") is not None
        or isinstance(q.seen, Plate)
        or (mode == "glyph-chat" and obj.get("references", True) is not True)
        or (isinstance(raw, bytes) and len(q.seen.folio) > 1)
    ):
        return None
    if isinstance(raw, bytes) and q.seen.kind == "folio":
        raw = q.seen.folio
    cell = whole(desk.agent.joint, raw)
    if cell is None or max(cell.height, cell.width) > 3 * min(cell.width, cell.height):
        return None
    writer = link.readers[mode]
    hyp = writer.identify(cell)
    if hyp.status == "outside":
        return None
    return writer, hyp


def open_surface(desk, hyp):
    from .stream_desk import packet

    joint = desk.agent.joint
    f = Folio((hyp.source.original,))
    return dict(
        **packet(joint, f, features=desk.features),
        estimate=hyp.page.head if hyp.page else "",
        kind="visual_index",
        book=None,
        wire=joint.transfer(f)[1],
        sign=None,
        visual_index=hyp.report(),
    )


def compose(desk, receipt, q, obj, send):
    from .stream_desk import packet, b64, require_int

    writer, hyp = receipt
    raw = obj.get("bias")
    if raw is not None and (not isinstance(raw, dict) or set(raw) != {"occurrence", "step", "nats"}):
        raise ValueError("Invalid drawing intervention")
    edit = Offset(**raw) if raw else None
    if edit and not hyp.accepted:
        raise ValueError("No illustrated page to edit")
    limit = 256 if writer.kind == "native" else require_int(obj.get("limit", 256), 1, 512)
    if edit and edit.step is not None and edit.step >= limit:
        raise ValueError("Step outside output")

    def step(t, g):
        if g is not None:
            send(
                dict(event="illustration", length=t.index + 1, digest=g.digest, gate=t.probability_image)
            )

    reply = writer._compose(
        hyp, q.question.folio, history=q.history, limit=limit, edit=edit, notify=step
    )
    trace = reply.report(full=True)
    if edit:
        trace["intervention"] = dict(bias=raw)
    joint = desk.agent.joint
    article = packet(joint, reply.article, features=desk.features) if reply.article else None
    return dict(
        generator=trace["generator"],
        raw=trace["raw"],
        reading=trace["reading"] or "",
        choice=obj["route"],
        status=reply.status,
        trace=trace,
        article=article,
        citations=pack_page(desk.agent.model.shelf, hyp.page) if hyp.page else None,
        thumbs=[b64(png(g.visual(52))) for g in reply.bank.cells],
        output=packet(joint, reply.visual, features=desk.features),
    )


def examples(desk, obj):
    """User state stays in the browser. Every comparison uses the registered optical network."""
    from .stream_desk import decode, b64, packet, mark

    t = perf_counter()
    if desk.signs is None:
        raise ValueError("Example model unavailable")
    if set(obj) - {"op", "bundle", "bank", "examples", "query", "keep", "replace", "may_be_missing"}:
        raise ValueError("Only pictures or a portable vocabulary are accepted")
    joint = desk.agent.joint
    reader = desk.signs.learner
    bank = Bank.deserialize(joint, decode(obj["bank"])) if obj.get("bank") else None

    def single(value):
        entry = mark(desk.agent, value)
        if isinstance(entry, Tape):
            entry = joint.read(entry).cells
        if isinstance(entry, str):
            raise ValueError("Only one image or cell is accepted")
        return one(entry, joint)

    if bank is not None:
        reader._agree(bank)
    if "keep" in obj:
        if bank is None or not isinstance(obj["keep"], list):
            raise ValueError("Need an ordered selection")
        bank = bank.select(obj["keep"])
    if "examples" in obj:
        controls = obj["examples"]
        if not isinstance(controls, list) or not 1 <= len(controls) <= 5:
            raise ValueError("One to five examples of the same sign")
        group = [single(v) for v in controls]
        if "replace" in obj:
            if bank is None:
                raise ValueError("No position to replace")
            bank = reader.replace(bank, obj["replace"], group)
        else:
            bank = reader.enroll([group], previous=bank)
    if bank is None:
        raise ValueError("Load an example bank or add the first drawing")
    answer = {}
    if "query" in obj:
        query = single(obj["query"])
        unknown = obj.get("may_be_missing", False)
        if not isinstance(unknown, bool):
            raise ValueError("Expected a Boolean for missing examples")
        if unknown:
            if desk.signs.refusal is None:
                raise ValueError("Missing-sign calibration unavailable")
            result, probabilities = desk.signs.refusal.apply(reader, bank, query)
        else:
            result = reader.apply(bank, query)
            probabilities = None
        answer = dict(
            result=result.report(),
            law=asdict(probabilities) if probabilities else None,
            may_be_missing=unknown,
            source=packet(joint, Folio((result.observation.original,))),
            answer=packet(joint, Folio((result.reply,))),
        )
    encoded = bank.serialize(joint)
    if len(encoded) > 13_500_000:
        raise ValueError("Use smaller examples for the portable vocabulary")
    return dict(
        event="examples",
        slots=bank.counts,
        bank=b64(encoded),
        seconds=perf_counter() - t,
        bytes=len(bank.code),
        sample=packet(joint, bank.samples),
        **answer,
    )
