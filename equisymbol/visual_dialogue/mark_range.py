"""Select anonymous ink from any stage of a turn. Never decode a preview."""

from __future__ import annotations

from . import reading, workspace

PANEL = 48


def layers(turn):
    """Full glyphs at each stage. Keep automatic cuts separate from optical guesses."""
    from .photograph import linked

    channels = {"answer": turn.glyphs.ink, "question": turn.question.glyphs}
    if turn.page is not None:
        channels["page"] = turn.page.glyphs
    for kind, seen in getattr(turn, "optics", {}).items():
        for label, items in (("crops", seen.cuts), ("proposed", seen.marks)):
            if items is not None:
                channels[kind + "-" + label] = items.glyphs
    for key, item in (("page", turn.page), ("question", turn.question)):
        if (source := linked(item)) is not None:
            channels[key + "-source"] = source
    channels["decisions"] = turn.result.answer.raw
    return {name: stream for name, stream in channels.items() if len(stream)}


def part(turn, field, start, stop):
    """Return an input restricted to [start, stop). Retain every original RGBA byte."""
    streams = layers(turn)
    if not isinstance(field, str) or field not in streams:
        raise ValueError("Choose a stream from this turn")
    marks = streams[field]
    if (
        not workspace.integer(start)
        or not workspace.integer(stop)
        or not 0 <= start < stop <= len(marks)
    ):
        raise ValueError("Choose a nonempty run of marks")
    return reading.channel(marks.take(range(start, stop)))


def request(chat, msg):
    """Serve either an overview or the actual pixels. No persistent server selection."""
    from ..reading_room import encoded, packet

    if (
        chat.last is None
        or msg.get("tab") != chat.token
        or not workspace.integer(msg.get("revision"))
        or msg["revision"] != chat.revision
    ):
        raise ValueError("Choose marks from the newest answer")
    field = msg.get("field")
    streams = layers(chat.last)
    if field is None:
        return dict(
            **chat.state, streams={k: len(v) for k, v in streams.items()}, limit=PANEL
        )
    start, stop = msg.get("start"), msg.get("stop")
    if workspace.integer(start) and workspace.integer(stop) and stop - start > PANEL:
        raise ValueError("Select a shorter run of marks")
    piece = part(chat.last, field, start, stop)
    if msg["op"] == "thumbnails":
        return dict(
            **chat.state,
            tiles=[encoded(reading.png(g.visual(72))) for g in piece.glyphs.cells],
        )
    if msg["op"] != "excerpt":
        raise ValueError("Choose a thumbnail or an excerpt")
    # The thumbnail never crosses the glyph boundary. Only the lossless EQG
    # payload is inserted into a future question.
    card = packet(piece)
    if len(card["value"]) > 42 << 20:
        raise ValueError("The original marks are too large for this editor")
    return dict(
        **chat.state,
        input=card,
        preview=encoded(
            reading.png(
                piece.glyphs.canvas(columns=min(len(piece.glyphs), 12), side=64)
            )
        ),
    )
