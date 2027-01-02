"""Compare unlabelled images by identity within a single request. Never retype a reply."""

from __future__ import annotations
import unicodedata

from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts.port import meaning
from . import stream

GAP = "\ufffc"


def key(g):
    return (g.width, g.height, g.rgba)


def addresses(named, images):
    """Allocate marks only for a call to the letter matcher, outside the named inputs."""
    forbidden = set(unicodedata.normalize("NFKC", named).casefold())
    # Use only simple supplementary letters with a stable one-to-one fold.
    # None is an identifier in the glyph vocabulary or the returned text.
    free = (chr(n) for n in range(0x20000, 0x2A6D7) if chr(n) not in forbidden)
    if len(images) > 8192:
        raise ValueError("Reduce the number of supplied shapes")
    result = {}
    for image in sorted(images):
        ch = next(free, None)
        if ch is None:
            raise ValueError("Insufficient local comparison space")
        result[image] = ch
    return result


def pair_rows(source, question):
    def raw(doc):
        if GAP not in doc.text:
            return {}
        pieces = PairedStrip.loads(doc.eqr).reading.cells
        found = {}
        for i, (ch, cell) in enumerate(zip(doc.text, pieces, strict=True)):
            if ch == GAP and meaning(cell) is None:
                found[i] = key(cell)
        return found

    p = raw(source)
    q = raw(question)
    codes = addresses(source.text + question.text, set(p.values()) | set(q.values()))

    def view(text, index):
        marks = list(text)
        for i, k in index.items():
            marks[i] = codes[k]
        return "".join(marks)

    return (
        view(source.text, p),
        view(question.text, q),
        dict(
            page=len(p),
            question=len(q),
            shapes=len(codes),
            shared=len(set(p.values()) & set(q.values())),
        ),
    )


def choose(net, grid, question):
    page, query, unknown = pair_rows(grid.doc, question)
    if unknown["page"]:
        form = stream.Table(None, stream.grid(page), None, {})
        if [[c.span for c in r] for r in form.rows] != [
            [c.span for c in r] for r in grid.rows
        ]:
            raise ValueError("Local marks would have changed the field boundaries")
    else:
        form = grid
    result = net.predict(form, query)
    return result, unknown
