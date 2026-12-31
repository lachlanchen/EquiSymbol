"""Use the measured ink of one reply in another question, including unnamed marks."""

from __future__ import annotations

from dataclasses import dataclass
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from radial import stream_exchange as wire


@dataclass(frozen=True)
class Insertion:
    """The inserted range is half open in the *question*, in glyph units."""

    packet: bytes
    start: int
    stop: int
    length: int


def marks(value: bytes | Folio | str, limit=256) -> Folio:
    """Parse a typed fragment, a physical strip or EQG. Never request a display transcription."""
    if isinstance(value, bytes):
        if len(value) > 32_000_000:
            raise ValueError("Question packet too large")
        joint = lexicon()
        value = joint.read(wire.loads(value, joint, pixels=32_000_000)).cells
    elif isinstance(value, str):
        if len(value) > limit:
            raise ValueError("Question fragment too long")
        spell = lexicon().alphabet.spelling
        value = Folio(tuple(spell.cell(c) for c in value))
    if not isinstance(value, Folio):
        raise TypeError("Supply text, an ordered strip or EQG bytes")
    if len(value) > limit or sum(g.width * g.height for g in value.cells) > 32_000_000:
        raise ValueError("Too many marks or pixels")
    return value.strip_labels()


def packet(ink: Folio) -> bytes:
    physical = ink.strip_labels()
    raw = wire.dumps(lexicon().encode(physical))
    if marks(raw, limit=len(physical)) != physical:
        raise ArithmeticError("Packet changed the received marks")
    return raw


def insert(prefix, answer: bytes | Folio, suffix) -> Insertion:
    """Splice at the caller's explicit cursor. Refuse a missing or overlong insertion."""
    if not isinstance(answer, (bytes, Folio)):
        raise TypeError("The answer must be a glyph stream")
    left, inside, right = map(marks, (prefix, answer, suffix))
    if not inside:
        raise ValueError("No answer marks")
    size = len(left) + len(inside) + len(right)
    if size > 256:
        raise ValueError("The completed question exceeds 256 marks")
    joined = Folio(left.cells + inside.cells + right.cells)
    start = len(left)
    return Insertion(packet(joined), start, start + len(inside), size)


def follow(reader, page, before, answer: bytes | Folio, after):
    """Run the next reading with no hidden state from the previous page."""
    link = insert(before, answer, after)
    return link, reader.read(page, link.packet)


def read_pair(reader, first_page, question, second_page, prefix, suffix):
    """Execute two actual calls. Pass the returned EQG across the boundary."""
    first = reader.read(first_page, question)
    if first[0].answer is None:
        return first, None, None
    mid = packet(first[0].answer.ink)
    link, second = follow(reader, second_page, prefix, mid, suffix)
    return first, link, second
