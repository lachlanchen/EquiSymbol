"""Carry an answer on paper. The only signal passed between pages is visible ink."""

from __future__ import annotations

from radial.stream_folio import Folio

from .linked_question import Insertion, insert, marks, packet


def extend(answer: bytes | Folio, question: Folio) -> Insertion:
    """Keep the first question, prefixing a physical strip and a single space."""
    if not isinstance(question, Folio) or not len(question):
        raise ValueError("The original reading of the question is missing")
    rest = Folio(marks(" ").cells + marks(question).cells)
    return insert("", answer, rest)


def ask(reader, first_page, question, second_page):
    """Use the first observed question again. A declined answer ends the chain."""
    first = reader.read(first_page, question)
    if first[0].answer is None:
        return first, None, None
    first_eqg = packet(first[0].answer.ink)
    carried = extend(first_eqg, first[1].question)
    return first, carried, reader.read(second_page, carried.packet)
