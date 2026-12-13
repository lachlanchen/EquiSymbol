"""A read-only comparison between glyph streams and a mounted edition.

The reader never gets to see these checks. A byte match attributes pixels
to a source. It says nothing about the truth of the source or whether the
writer asked for the right stage. The incoming question is not an input.
"""

from __future__ import annotations

from .stream_edition import CAPTIONS, portfolio, entry
from .stream_folio import Folio
from .stream_illustrated_writer import image


def key(g):
    return g.width, g.height, g.rgba


def heading(joint, stream):
    # The title is a *proposal*. Even a valid title does not grant source status.
    word = []
    for g in stream.cells[:97]:
        c = joint.known(g)
        if c is None:
            return None
        if c == "\n":
            return "".join(word) if word else None
        word.append(c)
    return None


def layout(spelling, stream, page, items):
    cursor = 0
    slots = []
    for part in entry(page, items).pieces:
        if isinstance(part, int):
            if cursor >= len(stream):
                return None
            slots.append(cursor)
            cursor += 1
        else:
            for c in part:
                if cursor >= len(stream) or key(spelling.cell(c)) != key(stream.cells[cursor]):
                    return None
                cursor += 1
    return slots if cursor == len(stream) else None


def examine(joint, shelf, stream, answer):
    """No learned state or title annotation is needed.

    Only displayed rectangular cells are considered here. Boundaries,
    invisible stops and optional readings have no authority as provenance.
    Return all possible source positions, including identical drawings.
    """
    if not isinstance(stream, Folio) or not isinstance(answer, Folio):
        raise TypeError("Expected two physical folios")
    painted = {j: g for j, g in enumerate(answer.cells) if joint.known(g) is None}
    found = {}
    for j, g in enumerate(stream.cells):
        if joint.known(g) is None:
            found.setdefault(key(g), []).append(j)
    outputs = [
        dict(index=j, pixels=g.digest, input=found.get(key(g), []), stages=[])
        for j, g in painted.items()
    ]
    data = dict(status="unverified", slots=[], outputs=outputs)
    title = heading(joint, stream)
    page = shelf.lookup(title) if title and shelf is not None else None
    if page is None:
        return data
    items = portfolio(page)
    if not items:
        return data
    for backwards, vector in ((False, items), (True, items[::-1])):
        slots = layout(joint.alphabet.spelling, stream, page, vector)
        if slots is None:
            continue
        values = {}
        intact = True
        for pos, item in zip(slots, vector, strict=True):
            seen = stream.cells[pos]
            expected = image(shelf, item)
            identical = key(seen) == key(expected)
            intact &= identical
            caption = CAPTIONS[item["stage"]]
            values.setdefault(key(expected), []).append(caption)
            data["slots"].append(
                dict(
                    index=pos,
                    caption=caption,
                    identical=identical,
                    received=seen.digest,
                    archived=expected.digest,
                    source=item["sha"],
                )
            )
        for row in outputs:
            row["stages"] = values.get(key(painted[row["index"]]), [])
        data.update(status="identical" if intact else "changed", title=page.head, reverse=backwards)
        break
    return data
