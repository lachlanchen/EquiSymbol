"""Read ordered picture streams with a compact decoder or a local visual partner."""

from __future__ import annotations

from dataclasses import dataclass
from .stream_dialogue import input_frame, Turn
from .stream_folio import Folio
from .stream_partner import Plane
from .stream_output import output


@dataclass(frozen=True)
class Page:
    photo: object
    pictures: Folio
    reading: str


def frame(codec, reading, question, *, capacity=1024, limit=128):
    """Use a complete leading string that fits, with no marker inside a glyph."""
    if not question.strip() or limit < 1:
        raise ValueError("Invalid question or length")
    user = Turn("user", question)
    body = [user]
    original = kept = 0
    if reading is not None:
        view = codec.project(reading)
        original = len(view.ids)
        room = capacity + 1 - limit - 6 - len(codec.encode(question))
        if room < 0:
            raise ValueError("Too long a question")
        if original > room:
            # The last allowed token can overlap the following byte piece.
            # Stop before their common glyph, then retokenize the prefix.
            end = view.spans[room][0]
            while end and len(codec.encode(reading[:end])) > room:
                end -= 1
            reading = reading[:end]
        kept = len(codec.encode(reading))
        body.insert(0, Turn("image", reading))
    ids, flags = input_frame(codec, body)
    if len(ids) + limit - 1 > capacity:
        raise ValueError("No answer space")
    return ids, flags, dict(original=original, kept=kept)


def compact(agent, question, reading, *, limit=128):
    """Return the actual model's unedited action and rejoined glyph sequences."""
    ids, flags, amount = frame(
        agent.model.codec, reading, question, capacity=agent.model.language.cfg.context, limit=limit
    )
    seq = agent.model.decoder.generate(ids, flags, limit=limit, requests=False, wire=False)
    visible = output(agent.channel, seq.ids, seq.stop)
    if visible.valid_utf8 and visible.text != seq.text:
        raise RuntimeError("Ambiguous native spelling")
    return visible, dict(ids=ids, flags=flags, amount=amount)


def views(page, mode, *, max_cells=1024):
    """Keep a full photo, each proposed source cell and its reading independent."""
    if mode not in ("combined", "photo", "glyphs", "reading", "question"):
        raise ValueError("Unknown source view")
    if mode == "question":
        return [], dict(cells=0, shown=0)
    if page is None or not 1 <= max_cells <= 2048:
        raise ValueError("A page and a bounded visual budget are required")
    parts = []
    shown = 0
    if mode in ("combined", "photo"):
        parts.extend(["原页：", Plane.photo(page.photo, max_patches=768)])
    if mode in ("combined", "glyphs") and len(page.pictures):
        shown = min(max_cells, len(page.pictures))
        anonymous = page.pictures.take(range(shown)).strip_labels()
        parts.extend(["\n按阅读顺序排列的原字形（从左向右逐行）：", Plane.folio(anonymous, columns=16)])
    if mode in ("combined", "reading"):
        parts.append("\n机器试读（可能有误）：" + page.reading)
    return parts, dict(cells=len(page.pictures), shown=shown)


def assisted(agent, question, page, mode, *, limit=128):
    pieces, amount = views(page, mode)
    pieces.append(("\n" if pieces else "") + question)
    call = agent.partner.make(pieces)
    result = agent.partner.generate(call, steps=limit)
    return result.result, dict(request=call.describe(), amount=amount)
