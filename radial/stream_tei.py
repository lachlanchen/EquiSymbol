"""Keep diplomatic spellings beside the ink in a local TEI P5 document.

Only caller-supplied images can fill a <g ref="#..."> site. The spelling in
the XML is available to a reader with the original file, never the visual
model. Unsupported structures remain explicit errors.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping
from .stream_publication import Book, Entry, SourceError, MAX_CELLS, xml, _name

TEI = "{http://www.tei-c.org/ns/1.0}"
KEY = re.compile(r"#[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")
OBJECT = "\ufffc"


@dataclass(frozen=True)
class Edition:
    book: Book
    addresses: tuple[tuple[str | None, ...], ...]

    def supplied(self, index: int, *, private=False) -> str:
        entry = self.book.entries[index]
        if entry.issue:
            raise SourceError(entry.issue)
        it = iter(self.addresses[index])

        def read():
            value = next(it)
            if not value or (not private and is_private(value)):
                return OBJECT
            return value

        return "".join(c if c != OBJECT else read() for c in entry.text)

    def at(self, index, tiles):
        return self.book.at(index, tiles)


def is_private(s):
    k = ord(s)
    return 0xE000 <= k <= 0xF8FF or 0xF0000 <= k <= 0xFFFFD or 0x100000 <= k <= 0x10FFFD


def _paragraph(el, i):
    content = []
    names = []
    labels = []
    issue = None

    def add(s):
        nonlocal issue
        if not s:
            return
        if OBJECT in s:
            issue = "Unaddressed object in source"
        # Breaks added by the XML editor are not visible whitespace here.
        content.append(re.sub(r"[ \t]*[\r\n]+[ \t]*", "", s))

    add(el.text)
    for x in el:
        tag = _name(x)
        if tag is None or tag in {"note", "pb", "lb", "anchor", "jl_byline"}:
            pass
        elif tag == "space":
            if x.get("quantity", "1") != "1":
                issue = "Ambiguous extent"
            content.append(" ")
        elif tag == "g":
            name = x.get("ref", "")
            reading = (x.text or "").strip() or None
            if (
                x.tag != TEI + "g"
                or len(x) > 0
                or not KEY.fullmatch(name)
                or (reading and len(reading) != 1)
            ):
                issue = "Missing local image key or compound reading"
            else:
                names.append(name[1:])
                labels.append(reading)
                content.append(OBJECT)
        else:
            issue = "Unsupported text or alternate reading"
        add(x.tail)
    text = re.sub(r"\s+", " ", "".join(content)).strip()
    if len(text) > MAX_CELLS:
        issue = "Paragraph too long"
    if tag_count := text.count(OBJECT) - len(names):
        raise SourceError(f"Unbound inline slot ({tag_count})")
    return Entry(0, "document.xml", i, i, "p", text, tuple(names), issue), tuple(labels)


def edition(data: bytes, resources: Mapping[str, bytes]) -> Edition:
    """Return the running main-text paragraphs and an independent spelling view."""
    if not isinstance(data, bytes) or not isinstance(resources, Mapping):
        raise TypeError("Use TEI document bytes and a map of local keys to bytes")
    root = xml(data)
    body = root.find(TEI + "text/" + TEI + "body")
    if root.tag != TEI + "TEI" or body is None:
        raise SourceError("Expected a TEI P5 text body")
    rows = []
    tags = []
    for i, el in enumerate(body.iter(TEI + "p")):
        if any(_name(x) in {"note", "p", "rdg", "app"} for x in el.iterancestors()):
            continue
        row, side = _paragraph(el, i)
        rows.append(row)
        tags.append(side)
    return Edition(Book(rows, resources.__getitem__), tuple(tags))
