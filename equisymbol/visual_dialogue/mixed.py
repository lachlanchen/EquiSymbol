"""Read an anonymous strip with photographs interleaved in the actual word order.

A picture has no permanent address in the vocabulary. Only losslessly legible
runs can take the inexpensive lexical route. Unknowns are never dropped.
"""

from __future__ import annotations
from dataclasses import dataclass
from itertools import groupby, chain
import torch
from PIL import Image

from radial.ilm.tokens import lexicon, Pieces
from radial.stream_folio import Glyph, Folio
from . import ink, prompt, session, reading

BUDGET = 1536
LARGEST = 8


def splice(*values):
    """Create an editable strip. Image bytes denote one whole inline rectangle.

    To analyze a full page with automatic regions instead, use reader.ingest.
    The model is never told which rectangles came from which argument.
    """
    cells = []
    pixels = 0
    for part in values:
        if isinstance(part, Pieces):
            part = part.text
        if isinstance(part, str):
            if len(part) > 8192:
                raise ValueError("Split a long request before rendering")
            run = (
                lexicon().alphabet.spelling.render(part.encode("utf-8")).cells
                if part
                else ()
            )
        elif isinstance(part, bytes):
            run = (Glyph.from_image(ink.photo(part)),)
        elif isinstance(part, Glyph):
            run = (part,)
        elif isinstance(part, Folio):
            run = part.cells
        elif isinstance(part, reading.Input) and part.page is None:
            run = part.glyphs.cells
        else:
            raise TypeError("Supply writing, a glyph stream or an inline picture")
        for g in run:
            pixels += g.width * g.height
            if pixels > ink.MAX_PIXELS or len(cells) >= 8192:
                raise ValueError("The combined strip is too long or too large")
            cells.append(g.anonymous())
    return reading.channel(Folio(tuple(cells)))


def runs(value):
    """Word runs are maximal. Each unknown image retains its own spatial grid."""
    if value.page is not None:
        return ()
    book = lexicon()
    entries = ((book.known(g), g) for g in value.glyphs.cells)
    result = []
    for readable, items in groupby(entries, key=lambda r: r[0] is not None):
        if readable:
            text, marks = zip(*items)
            text = "".join(text)
            recovered = book.alphabet.spelling.render(
                text.encode("utf-8")
            ).strip_labels()
            if recovered.cells != marks:
                return ()
            result.append(text)
        else:
            result.extend(g for _, g in items)
    return tuple(result)


def codes(tokenizer, s):
    if "<|" in s:
        raise ValueError("Use visible content without internal roles")
    row = tuple(tokenizer.encode(s, add_special_tokens=False))
    if not row or min(row) < 0 or max(row) >= prompt.PAD:
        raise ValueError("Unusable lexical run")
    if (
        tokenizer.decode(
            row, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        != s
    ):
        raise ValueError("The tokenizer changes a spelling")
    return row


def surround(t):
    single = prompt.script(t, [None], [1])
    at = single.index(prompt.IMAGE_ID)
    begin = t.convert_tokens_to_ids("<|vision_start|>")
    end = t.convert_tokens_to_ids("<|vision_end|>")
    if (single[at - 1], single[at + 1]) != (begin, end):
        raise ValueError("Incompatible visual vocabulary")
    return single[: at - 1], (begin, end), single[at + 2 :]


def rectangle(g):
    im = g.original()
    canvas = Image.new("RGB", im.size, "white")
    canvas.paste(im, mask=im.getchannel("A"))
    return canvas


@dataclass(frozen=True)
class Plan:
    target: prompt.Prompt
    route: str
    # Half-open offsets in the supplied glyphs, then lengths in model positions
    runs: tuple[tuple[int, int, str, int], ...] = ()
    fallback: str | None = None

    def receipt(self):
        return dict(
            route=self.route,
            positions=len(self.target.ids),
            pictures=[p.length for p in self.target.planes],
            runs=self.runs,
            fallback=self.fallback,
        )


def arrange(proc, pieces, *, front=False, page=None):
    """Return a plan, or refuse the mixed path without editing the source."""
    n = sum(isinstance(piece, Glyph) for piece in pieces)
    if not 1 <= n <= LARGEST or not any(
        isinstance(p, str) and p.strip() for p in pieces
    ):
        raise ValueError("Unsupported number or arrangement of pictures")
    t = proc.tokenizer
    prefix, (left, right), suffix = surround(t)
    layout = []
    offset = 0
    planes = []
    blocks = []

    def block(plane):
        planes.append(plane)
        return (left,) + (prompt.IMAGE_ID,) * plane.length + (right,)

    if page is not None:
        prefix += block(page)
    for piece in pieces:
        if isinstance(piece, Glyph):
            category = "picture"
            k = 1
            ids = block(prompt.Plane.prepare(proc, rectangle(piece), BUDGET // n))
        else:
            category = "writing"
            k = len(piece)
            ids = codes(t, piece)
        layout.append((offset, offset + k, category, len(ids)))
        blocks.append((category, ids))
        offset += k
    if front:
        blocks.sort(key=lambda b: b[0] != "picture")
    joined = prefix + tuple(chain.from_iterable(v for _, v in blocks)) + suffix
    return Plan(
        prompt.Prompt(joined, tuple(planes)),
        "front" if front else "inline",
        tuple(layout),
    )


def plan(proc, q, *, source=None, mode="auto"):
    """Auto preserves established typed and page routes and changes mixed strips only."""
    if mode not in ("auto", "front", "compact", "large", "original"):
        raise ValueError("No such reading mode")
    if mode in ("auto", "original") and (text := q.lexical(proc.tokenizer)) is not None:
        return Plan(session.question(proc, source, text), "lexical")
    reason = None
    if mode in ("auto", "front") and q.page is None:
        parts = runs(q)
        if any(isinstance(v, str) for v in parts) and any(
            isinstance(v, Glyph) for v in parts
        ):
            try:
                return arrange(
                    proc,
                    parts,
                    front=mode == "front",
                    page=source.plane if source is not None else None,
                )
            except ValueError as err:
                reason = str(err)
    size = BUDGET if mode == "large" else prompt.ASK
    visual = session.show(proc, None, q.visual(), size)
    return Plan(
        session.question(proc, source, visual),
        "large" if mode == "large" else "compact",
        fallback=reason,
    )


@torch.inference_mode()
def write(
    dialog,
    value,
    *,
    mode="auto",
    limit=192,
    follow=False,
    before_feedback=None,
    inspect=None,
    observe_prompt=None,
):
    """Keep the same session, feedback channel, optional page and follow-up history."""
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1024:
        raise ValueError("Use a positive answer limit up to 1024")
    m = dialog.model
    with m.lock:
        dialog._check()
        q = reading.take(value, m.detector)
        if follow and dialog.history is None:
            raise ValueError("No complete response to follow")
        view = plan(m.proc, q, source=None if follow else dialog.source, mode=mode)
        if follow:
            target = session.continued(m.proc.tokenizer, dialog.history, view.target)
            past = dialog.history if dialog.reuse else None
        else:
            target = view.target
            past = dialog.head
        dialog.active = True
        try:
            if observe_prompt is not None:
                observe_prompt(target)
            with m.enabled():
                output, history = dialog._generate(
                    target, past, limit, before_feedback, None, inspect
                )
            dialog.history = history
        finally:
            dialog.active = False
        result = session.Result(
            output, q, m.name, len(target.ids), past.n if past else 0, follow, False
        )
        return result, view.receipt()
