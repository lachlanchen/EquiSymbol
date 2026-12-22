"""Common page and question interface, with or without names for the marks."""

from PIL import Image

from radial.ilm.tokens import Pieces
from radial.stream_folio import Folio
from . import ink, positioned, prompt

SHORT = "Give only the shortest correct answer in the language of the question."
DOUBLE = (
    "The first image shows the scene. Read the question in the second image. " + SHORT
)
SINGLE = "Read the question in the image. " + SHORT


def letters(q):
    return q.text if isinstance(q, Pieces) else q


def text_turn(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Expected a question in ordinary text")
    return [None, "The image shows the scene.\n" + question + "\n" + SHORT]


def picture_turn(page):
    return [None, None, DOUBLE] if page else [None, SINGLE]


def plane(value):
    value = letters(value)
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("Empty question")
        value, _ = positioned.shape(value)
    if isinstance(value, positioned.Paragraph):
        return value.image()
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, bytes):
        img = ink.photo(value)
        return img if min(img.size) >= 32 else ink.snapshot(value)
    if not isinstance(value, Folio):
        raise TypeError("Use text, token pieces, a photograph or a glyph stream")
    return ink.snapshot(value)


def request(proc, question, *, page=None, typed=False):
    """A packet and its displayed pixels issue the same anonymous request."""
    views = []
    if page is not None:
        views.append(prompt.Plane.prepare(proc, plane(page), prompt.PAGE))
    if typed:
        q = letters(question)
        if not isinstance(q, str) or not q.strip():
            raise ValueError("A typed request requires an ordinary question")
        turns = text_turn(q) if views else [q + "\n" + SHORT]
    else:
        turns = picture_turn(bool(views))
        views.append(prompt.Plane.prepare(proc, plane(question), prompt.ASK))
    ids = prompt.script(proc.tokenizer, turns, [v.length for v in views])
    return prompt.Prompt(tuple(ids), tuple(views))
