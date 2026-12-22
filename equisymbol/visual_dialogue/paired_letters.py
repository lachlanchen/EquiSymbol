"""One visual key per expression, an independent picture for either reply."""

from __future__ import annotations
import torch
from .phrase_writer import Eye, Book, Writer


def check(books):
    """Rows must be aligned in term order. No two terms may share output pixels."""
    if len(books) != 2:
        raise ValueError("Require two editions")
    a, b = books
    if a.terms != b.terms or a.classes != b.classes or a.device != b.device:
        raise ValueError("Incompatible books")
    if any(v.n != v.terms for v in books):
        raise ValueError("Ambiguous row labels")


def combine(a: Eye, b: Eye) -> tuple[Eye, Eye]:
    """Do not normalise the midpoint. Both readers share just this storage."""
    if a.phrases.shape != b.phrases.shape or a.phrases.ndim != 2:
        raise ValueError("Expected corresponding word matrices")
    compiled = (a.phrases + b.phrases) * 0.5
    return Eye(a.cells, compiled), Eye(b.cells, compiled)


def prepare(writer: Writer, books: tuple[Book, Book] | list[Book]):
    check(books)
    return combine(*(writer.eye(b) for b in books))


def dynamic(writer: Writer, field: torch.Tensor, active: Book, other: Book):
    """Read active pixels. Learn both target renderings from this loss."""
    a, _ = prepare(writer, (active, other))
    return writer(field, active, a)
