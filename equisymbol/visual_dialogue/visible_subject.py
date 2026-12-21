"""Find a visual name before consulting an edition. Retain the original optical evidence."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from functools import lru_cache

import torch
from safetensors.torch import load_file
from radial.stream_folio import Folio, png
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier

from . import (
    chronology,
    fovea,
    pictured_catalogue as m,
    shape_names,
    subject,
    verify_name,
    volume,
)


def locator(path, expected, alphabet):
    raw = Path(path)
    if not expected or sha256(raw.read_bytes()).hexdigest() != expected:
        raise ValueError("Different fixation model")
    net = fovea.PointNet()
    net.load_state_dict(load_file(raw, device="cpu"), strict=True)
    return subject.Locator(net.eval().requires_grad_(False), alphabet)


@dataclass(frozen=True)
class Proposal:
    name: str | None
    source: str
    reason: str
    certified: bool | None
    confidence: float | None

    def record(self):
        return dict(
            name=self.name,
            source=self.source,
            reason=self.reason,
            certified=self.certified,
            template_score=self.confidence,
        )


def from_open(decision):
    return Proposal(
        decision.name if decision.certified else None,
        "open",
        "stopped_name" if decision.certified else "uncertified",
        decision.certified,
        None,
    )


def from_point(p):
    title = p.title
    score = p.match.score if p.match is not None else None
    if title is None:
        return Proposal(None, "fixation", "unreadable", None, score)
    return Proposal(title.text, "fixation", "optical_match", None, score)


def checked(point, decision, check):
    proposed = from_point(point)
    if proposed.name is not None:
        return proposed
    back = from_open(decision)
    if not back.name:
        return back
    value = check[0] if check is not None else None
    if value is None or value < shape_names.MIN_SCORE:
        return Proposal(None, "open", "insufficient_visual_evidence", True, value)
    return Proposal(back.name, "open", "verified_fallback", True, value)


def choices(read, points, evidence):
    op = read["open"]
    out = {
        "open": from_open(op),
        "point": from_point(points["joint"]),
        "joint": checked(points["joint"], op, evidence),
    }
    if "previous" in points:
        out["previous"] = checked(points["previous"], op, evidence)
    if "closed" in read:
        d = read["closed"]
        out["closed"] = Proposal(d.name, "closed", "catalogue_mode", d.certified, None)
    return out


def title_stream(name):
    if name is None:
        return None
    if not volume.han(name):
        raise ValueError("Expected a single Han mark")
    alphabet = lexicon()
    glyph = alphabet.alphabet.spelling.cell(name)
    out = Carrier.make(alphabet, Folio((glyph,)))
    received = Carrier.receive(alphabet, out.payload)
    if (
        received.characters != (name,)
        or received.corrections
        or received.ink != out.ink
    ):
        raise ArithmeticError("Irreversible title")
    return received


def entry(book, letters):
    """Only the title *read from the glyph packet* can open an entry."""
    if letters is None:
        return None, "unreadable"
    (key,) = Carrier.receive(lexicon(), letters.payload).characters
    if not isinstance(key, str) or not volume.han(key):
        raise ValueError("No single character in the proposal")
    page = book.lookup(key)
    if page is None or page.head != key or not volume.pictures(page):
        return None, "missing"
    try:
        table, _ = volume.table(book, page)
        table.render()
    except ValueError:
        return None, "unprintable"
    return table, "opened"


@dataclass
class Reading:
    decisions: dict
    candidates: dict
    points: dict
    evidence: tuple | None
    order: dict
    clocks: dict


class Eye:
    """Open search has no access to the lookup table. Comparators are optional."""

    def __init__(self, reader, pointer, *, previous=None, closed=None):
        self.reader = reader
        self.points = {"joint": pointer}
        if previous is not None:
            if pointer.alphabet is not previous.alphabet:
                raise ValueError("Use one visual alphabet")
            self.points["previous"] = previous
        self.open = m.index(pointer.alphabet.names)
        self.closed = closed

    @torch.inference_mode()
    def inspect(self, image, *, archive=None, compare=False):
        if image.mode != "RGB":
            raise ValueError("Use a visible RGB question")
        net = self.reader.net
        begin = m.now(net)
        points = {
            name: eye.read(image)
            for name, eye in self.points.items()
            if compare or name == "joint"
        }
        return self._finish(image, points, begin, archive, compare)

    def _finish(self, image, points, begin, archive, compare):
        """Continue the same full read after an edition-independent optical pass."""
        net = self.reader.net
        located = m.now(net)
        base, *rest = m.prepare(self.reader.proc, image)
        codes = m.marks(self.reader.proc)
        signals = m.surface.partner().book()
        memory = m.picture_memory.PictureMemory(net, base)
        primed = m.now(net)

        @lru_cache(maxsize=40)
        def observe(sequence):
            row = (
                memory.read([m.queue(signals, base, sequence)]).logits[0].cpu().numpy()
            )
            if archive is not None:
                archive("name", sequence, row)
            return row

        # Consult only the independent alphabet in deployment. In the comparison
        # complete the proposal first. Compute the closed control last.
        read = {}
        evidence = None
        if compare or points["joint"].title is None:
            proposal = self.open.decide(observe, budget=m.MAX_CALLS)
            read["open"] = proposal
            if proposal.certified:
                if m.visual_title(proposal) is None:
                    raise ArithmeticError("Certified empty name")
                evidence = verify_name.evidence(image, proposal.name)
            decisions = choices(read, points, evidence)
        else:
            decisions = {"joint": from_point(points["joint"])}
        selected = m.now(net)
        logits = memory.read(rest).logits.cpu().numpy()
        if archive is not None:
            for j, row in enumerate(logits):
                archive("order", (j,), row)
        direction = m.decision(logits, codes)
        crossed = m.now(net)
        if compare and self.closed is not None:
            read["closed"] = self.closed.decide(observe, budget=m.MAX_CALLS)
            decisions = choices(read, points, evidence)
        end = m.now(net)
        clocks = dict(
            page=memory.size,
            cache_bytes=memory.bytes,
            visual=base.planes[0].length,
            optical_s=located - begin,
            visual_s=primed - located,
            subject_s=selected - primed,
            direction_s=crossed - selected,
            extra_closed_s=end - crossed,
            reader_s=end - begin,
            distinct_title_calls=observe.cache_info().misses,
        )
        observe.cache_clear()
        return Reading(decisions, read, points, evidence, direction, clocks)


@dataclass
class Answer(m.Response):
    reading: Reading
    edition: str

    def export(self):
        meta, files = super().export()
        meta.update(version="illustrated-subject/1", source=self.edition)
        point = self.reading.points["joint"]
        meta["fixation"] = point.record()
        if point.crop is not None:
            files["fixation.png"] = png(point.crop.original())
            files["fixation.eqg"] = Carrier.make(lexicon(), point.stream).payload
        if "open" in self.reading.candidates:
            meta["independent_search"] = self.reading.candidates["open"].record()
        meta["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
        return meta, files


class Catalogue:
    def __init__(self, eye, book, edition):
        self.eye = eye
        self.reader = eye.reader
        self.book = book
        self.edition = edition
        self.caption = chronology.restore()

    @torch.inference_mode()
    def ask(self, *question):
        with self.reader.lock:
            q = self.reader.compose(*question)
            reading = self.eye.inspect(q.picture())
            name = reading.decisions["joint"]
            t = perf_counter()
            letters = title_stream(name.name)
            table, status = entry(self.book, letters)
            answer = None
            if table is not None:
                answer = chronology.write(
                    table,
                    chronology.observe(self.caption, table),
                    reading.order["reverse"],
                )
            if name.name is None:
                status = name.reason
            view = m.Readout(
                name,
                letters,
                reading.order,
                reading.clocks | dict(book_s=perf_counter() - t),
            )
            return Answer(
                self.reader.about, q, view, status, table, answer, reading, self.edition
            )
