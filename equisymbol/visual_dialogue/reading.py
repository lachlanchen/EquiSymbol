"""A common visible input for the visual writer.

Only the glyphs and, when present, their page geometry survive the boundary.
Decoding the public alphabet is exact. No approximate reading authorizes removal
of a picture from the context.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Mapping

from radial.ilm.tokens import Pieces, lexicon
from radial.stream_folio import Folio, Glyph, png
from equisymbol.visible_reply import Carrier
from . import exchange, ink, layout, prompt, session

FLAT = frozenset(("glyphs.eqg",))
PAGE = frozenset(("positions.json", "paper.png", "words.eqg"))


def spelled(line):
    """Use exactly the same alphabet as the writer, including explicit code tiles."""
    if not isinstance(line, str) or not line.strip() or len(line) > 8192:
        raise ValueError("Enter a nonempty request of at most 8192 characters")
    return lexicon().alphabet.spelling.render(line.encode("utf-8")).strip_labels()


def opaque(value):
    """Validate the public packet. Never accept a caller's cached transcription."""
    packet = Carrier.receive(lexicon(), value)
    if packet.corrections:
        raise ValueError("Input required a channel correction. Please resend.")
    return packet.ink


def channel(visible, *, page=None):
    # Strip coordinates, suggestions and names from every rectangle.
    if not isinstance(visible, Folio):
        raise TypeError("Expected a strip of visible glyphs")
    stream = visible.strip_labels()
    if page is not None:
        if not isinstance(page, layout.Page) or stream != page.words:
            raise ValueError("Wrong visible stream for this page")
    elif not len(stream):
        raise ValueError("A question cannot be an empty strip")
    if (
        not len(stream) <= 8192
        or sum(c.width * c.height for c in stream.cells) > ink.MAX_PIXELS
    ):
        raise ValueError("Split the stream into shorter portions")
    return Input(stream, page)


@dataclass(frozen=True, slots=True)
class Input:
    """Passable between models. There is deliberately no field for an original string."""

    glyphs: Folio
    page: layout.Page | None = None

    def __post_init__(self):
        if self.glyphs != self.glyphs.strip_labels():
            raise ValueError("Supply anonymous marks")
        if self.page is not None and self.page.words != self.glyphs:
            raise ValueError("The stream and its positions disagree")

    @property
    def positions(self):
        return self.page.places if self.page is not None else None

    def replace(self, index, mark):
        """Intervene before reading. The next lookup sees the changed pixels."""
        if (
            not isinstance(mark, Glyph)
            or not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < len(self.glyphs)
        ):
            raise ValueError("Choose a mark within the input")
        if self.page is None:
            cells = list(self.glyphs.cells)
            cells[index] = mark.anonymous()
            return channel(Folio(tuple(cells)))
        revised = self.page.render(changes={index: mark})
        return take(layout.Page.take(revised, self.page.places))

    def assets(self):
        """A picture also needs the remaining paper and where to put the marks."""
        if self.page is not None:
            return self.page.pack()
        return {"glyphs.eqg": Carrier.make(lexicon(), self.glyphs).payload}

    def inspect(self):
        if self.page is not None:
            return dict(regions=len(self.glyphs), size=self.page.size, positioned=True)
        joint = lexicon()
        known = [joint.known(g) for g in self.glyphs.cells]
        n = sum(x is None for x in known)
        escaped = sum(
            k is not None and k not in joint.alphabet.spelling.tiles.table
            for k in known
        )
        return dict(cells=len(known), unknown=n, escapes=escaped, positioned=False)

    def spelling(self):
        """Only a complete match to the pixels of the fixed alphabet."""
        if self.page is not None:
            return None
        joint = lexicon()
        visible = []
        for g in self.glyphs.cells:
            c = joint.known(g)
            if c is None:
                return None
            visible.append(c)
        text = "".join(visible)
        if not text.strip():
            return None
        if spelled(text) != self.glyphs:
            raise ArithmeticError("Non-invertible spelling")
        return text

    def lexical(self, tokenizer):
        """Read the ink, never auxiliary names. Guard tokenizer normalization."""
        text = self.spelling()
        if text is None or "<|" in text:
            return None
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids or any(t >= prompt.PAD or t < 0 for t in ids):
            return None
        decoded = tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return decoded if decoded == text else None

    def visual(self):
        """Keep measured coordinates. Reflow fully readable lines in the training font."""
        if self.page is not None:
            return self.page
        text = self.spelling()
        if text is not None:
            readable = prompt.drawable(text)
            if ink.supported(readable):
                return ink.typeset(readable).strip_labels()
        return self.glyphs

    def picture(self):
        plane = self.visual()
        return plane.render() if isinstance(plane, layout.Page) else ink.snapshot(plane)

    def question(self, tokenizer, *, sight=False):
        if not sight:
            decoded = self.lexical(tokenizer)
            if decoded is not None:
                return decoded, True
        return self.visual(), False


def restore(files: Mapping[str, bytes]):
    if set(files) == FLAT:
        return channel(opaque(files["glyphs.eqg"]))
    if set(files) == PAGE:
        return take(layout.Page.unpack(files))
    raise ValueError(
        "Use an EQG strip, or keep the coordinates, paper and word stream together"
    )


def folder(path):
    p = Path(path)
    keys = {k for k in FLAT | PAGE if (p / k).is_file()}
    if keys not in (PAGE, FLAT):
        raise ValueError("Expected one complete stored input")
    if sum((p / k).stat().st_size for k in keys) > 72 << 20:
        raise ValueError("Split the saved page")
    return restore({k: (p / k).read_bytes() for k in keys})


def take(value, detector=None):
    """Bytes denote a still image. Use restore for previously exported bytes."""
    if isinstance(value, Input):
        return channel(value.glyphs, page=value.page)
    if isinstance(value, Carrier):
        return channel(opaque(value.payload))
    if isinstance(value, Folio):
        return channel(value)
    if isinstance(value, Pieces):
        value = value.text
    if isinstance(value, str):
        return channel(spelled(value))
    if isinstance(value, bytes):
        if detector is None:
            raise ValueError("Image input needs the reader's detector")
        value = layout.read(detector, ink.photo(value))
    if isinstance(value, layout.Page):
        return channel(value.words, page=value)
    raise TypeError("Supply text, tokens, glyphs, an image or a stored page")


@dataclass(frozen=True)
class Turn:
    question: Input
    page: Input | None
    lexical: bool
    result: session.Result

    @property
    def glyphs(self):
        return self.result.answer.displayed

    def export(self, model):
        """Preserve both the early visual decisions and the final editable answer."""
        a = self.result.answer
        lead = Carrier.make(lexicon(), a.raw)
        data = {
            "answer.eqg": self.glyphs.payload,
            "answer.png": exchange.preview(self.glyphs.ink),
            "decisions.eqg": lead.payload,
            "decisions.png": exchange.preview(lead.ink),
        }
        inputs = {}
        for group, sheet in (("question", self.question), ("page", self.page)):
            if sheet is None:
                continue
            inputs[group] = sheet.inspect()
            data.update({group + "/" + k: v for k, v in sheet.assets().items()})
            data[group + ".png"] = png(sheet.picture())
        record = dict(
            version="reading/1",
            model=model.about,
            inputs=inputs,
            path="readback" if self.lexical else "vision",
            prompt_positions=self.result.prompt_positions,
            stop=a.stop,
            text=a.text,
            answer=a.record(),
            files={k: sha256(v).hexdigest() for k, v in data.items()},
        )
        return record, data


def ask(model, question, *, page=None, sight=False, limit=192, before_feedback=None):
    """One independent turn. Both branches use the same writer and feedback channel."""
    with model.lock:
        q = take(question, model.detector)
        src = None if page is None else take(page, model.detector)
        request, typed = q.question(model.proc.tokenizer, sight=sight)
        answer = model.answer(
            request,
            page=src.visual() if src is not None else None,
            typed=typed,
            limit=limit,
            before_feedback=before_feedback,
        )
        return Turn(q, src, typed, answer)
