"""Read the written page or write the chosen quote. The only bridge is EQR."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

from equisymbol.paired_stream import PairedStrip


def digest(data):
    return sha256(data).hexdigest()


@dataclass(frozen=True)
class Record:
    """A completed or failed stage. Always retain a partial piece of writing."""

    kind: str
    packet: bytes | None
    text: str
    complete: bool
    elapsed: float
    detail: dict

    @property
    def identity(self):
        return digest(self.packet) if self.packet is not None else None

    def describe(self):
        return dict(
            kind=self.kind,
            packet=self.identity,
            text=self.text,
            complete=self.complete,
            seconds=self.elapsed,
            detail=self.detail,
        )


def fail(op, start, reason, **pins):
    return Record(op, None, "", False, perf_counter() - start, dict(pins, error=reason))


def paper_trace(crop, written, start, end):
    """Project an interval of writing to whole source contexts, with mark offsets.

    Section ends and crop indices are exclusive. Blank runs at a section join
    belong to neither section. A route to a repeated mark need not be unique.
    """
    if crop is None or written.packet is None or written.kind != "write":
        raise ValueError("A source and a written page are required")
    d = written.detail
    if digest(crop) != d["input_sha256"] or written.identity != d["output_sha256"]:
        raise ValueError("Different source or written page")
    page = PairedStrip.loads(crop)
    m = len(PairedStrip.loads(written.packet))
    if not (0 <= start < end <= m == d["glyphs"]):
        raise ValueError("Answer outside the writing")
    offsets = d["source_cells"]
    if (
        not offsets
        or len(offsets) != d["source_marks"]
        or offsets[0] < 0
        or offsets[-1] >= len(page)
        or any(u >= v for u, v in zip(offsets, offsets[1:]))
    ):
        raise ValueError("Invalid source map")
    found = []
    prior = 0
    boundary = 0
    for number, part in enumerate(d["parts"]):
        u, v = part["source_marks"]
        a, b = part["target_marks"]
        if not (prior <= u < v <= len(offsets) and a == boundary and a <= b <= m):
            raise ValueError("Broken section boundary")
        prior, boundary = v, b
        left, right = max(start, a), min(end, b)
        if left < right:
            lo, hi = offsets[u], offsets[v - 1] + 1
            section = page.select(lo, hi)
            found.append(
                dict(
                    section=number,
                    question_hit=[left, right],
                    written=[a, b],
                    source=[lo, hi],
                    ink=section.original.fingerprint,
                    proposed=section.reading.fingerprint,
                )
            )
    if (
        boundary != m
        or sum(w["question_hit"][1] - w["question_hit"][0] for w in found)
        != end - start
    ):
        raise ValueError("Incomplete section coverage")
    return found


class Bridge:
    """One active reader and one active writer. No fallback to text between them."""

    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer

    def acquire(self, source):
        at = perf_counter()
        try:
            page = self.reader.read(source)
        except ValueError as e:
            return fail("read", at, str(e))
        return Record(
            "read", page.eqr, page.text, True, perf_counter() - at, page.record
        )

    def answer(self, page, question):
        at = perf_counter()
        pins = dict(page_packet=page.identity, question_packet=question.identity)
        if not page.packet or not question.packet:
            return fail("answer", at, "input unavailable", **pins)
        try:
            result = self.reader.read(page.packet, question.packet)
        except ValueError as e:
            return fail("answer", at, str(e), **pins)
        rec = result.record
        i, j = rec["bounds"]
        if PairedStrip.loads(page.packet).select(i, j) != PairedStrip.loads(result.eqr):
            raise RuntimeError("Reply lost its source marks")
        if page.kind == "write":
            # The coverage map itself is constructed with the caller's original page.
            pins["writer_source"] = page.detail["input_sha256"]
        return Record(
            "answer",
            result.eqr,
            result.text,
            page.complete and question.complete and bool(result.text.strip()),
            perf_counter() - at,
            dict(rec, **pins),
        )

    def write(self, source):
        at = perf_counter()
        if not source.packet:
            return fail("write", at, "input unavailable", input_sha256=None)
        try:
            reply = self.writer.respond(source.packet)
        except ValueError as e:
            return fail("write", at, str(e), input_sha256=source.identity)
        rec = reply.trace
        if rec["input_sha256"] != source.identity or rec["output_sha256"] != (
            digest(reply.packet) if reply.packet else None
        ):
            raise RuntimeError("Writing record differs from its glyphs")
        if rec.get("edited"):
            raise RuntimeError("A model reply cannot include manual changes")
        return Record(
            "write",
            reply.packet or None,
            reply.text,
            source.complete
            and bool(rec["complete"])
            and bool(reply.packet and reply.text.strip()),
            perf_counter() - at,
            rec,
        )

    def through_page(self, crop, writing, question):
        if crop.identity != writing.detail.get("input_sha256"):
            raise ValueError("This translation belongs to a different page")
        result = self.answer(writing, question)
        if result.packet:
            sections = paper_trace(crop.packet, writing, *result.detail["bounds"])
            return Record(
                result.kind,
                result.packet,
                result.text,
                result.complete,
                result.elapsed,
                dict(result.detail, contexts=sections),
            )
        return result

    def reopen(self, piece):
        if not piece.packet:
            return None
        repeated = self.acquire(piece.packet)
        if (
            not repeated.packet
            or piece.packet != repeated.packet
            or repeated.text != piece.text
        ):
            raise RuntimeError("The same reading was not recovered")
        return repeated
