"""Read a selected paragraph without keeping a server-side copy of the book."""

from base64 import b64encode
from dataclasses import asdict

from .stream_publication import Book, SourceError
from .stream_exchange import dumps


def browse(joint, blob, *, term="", pictures=None, start=0):
    """Search book text locally. Deliver only the chosen block to the model."""
    if (
        not isinstance(term, str)
        or len(term) > 200
        or (pictures is not None and not isinstance(pictures, bool))
    ):
        raise ValueError("Check search settings")
    if not isinstance(start, int) or isinstance(start, bool) or not 0 <= start < 150000:
        raise ValueError("Check paragraph number")
    edition = Book.epub(blob)
    term = term.strip().casefold()
    hits = []
    illustrated = []
    total = bad = 0
    for i, b in enumerate(edition.entries):
        if b.issue:
            bad += 1
            continue
        if not b.text:
            continue
        total += 1
        if term and term not in b.text.casefold():
            continue
        hits.append(i)
        if b.sources:
            illustrated.append(i)
    images = bool(illustrated) if pictures is None else pictures
    order = illustrated if images else hits
    count = len(order)
    reply = dict(
        event="volume",
        matches=count,
        blocks=total,
        skipped=bad,
        pictures=images,
        illustrated=len(illustrated),
        n=start,
    )
    if not count:
        return reply
    if start >= count:
        raise ValueError("No such match")
    i = order[start]
    entry = edition.entries[i]
    reply.update(index=i, chapter=entry.chapter, position=entry.block, member=entry.member)
    try:
        row = edition.at(i, joint.alphabet.spelling.tiles)
        data = dumps(row.tape(joint))
        if len(data) > 13_500_000:
            raise SourceError("The visual file is too large for this view")
        reply.update(eqg=b64encode(data).decode("ascii"), sources=[asdict(p) for p in row.pictures])
    except (SourceError, ValueError) as exc:
        reply.update(unavailable=str(exc))
    return reply
