"""Bind visible image words to local actions in the native language model.

A string can mention a marker in prose. Only a physical image in the
input surface can allocate a new word. New words cannot spell role tags.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache

from .stream_codec import ASSISTANT, PICTURE, USER, START, END, V, LIMIT
from .stream_folio import Folio
from .stream_tape import Tape
from .stream_weave import Bank, weave

PICTURES = 128


@dataclass(frozen=True)
class Line:
    """Strings and nonnegative ephemeral image identifiers, in input order."""

    pieces: tuple[str | int, ...]

    def __post_init__(self):
        for p in self.pieces:
            if isinstance(p, str):
                p.encode()
            elif isinstance(p, bool) or not isinstance(p, int) or p < 0:
                raise ValueError("A visual part needs a nonnegative picture index")

    def render(self, spelling, fetch):
        cells = []
        for x in self.pieces:
            if isinstance(x, int):
                cells.append(fetch(x).anonymous())
            else:
                cells.extend(spelling.render(x.encode()).cells)
        return Folio(tuple(cells))

    def words(self, lookup, slots, handles=False):
        result = []
        text = []

        def flush():
            if text:
                result.extend(lookup("".join(text)))
                text.clear()

        for part in self.pieces:
            if isinstance(part, str):
                text.append(part)
            elif handles:
                text.append(f"[G{1+slots[part]}]")
            else:
                flush()
                result.append(V + slots[part])
        flush()
        return result


@dataclass(frozen=True)
class Message:
    user: Line
    page: Line | None = None
    answer: Line | None = None

    def bind(self, lookup, *, handles=False):
        prompt = [START]
        names = {}
        for tag, line in ((PICTURE, self.page), (USER, self.user)):
            if line is not None:
                for key in line.pieces:
                    if isinstance(key, int):
                        names.setdefault(key, len(names))
                prompt.extend([tag, *line.words(lookup, names, handles), END])
        prompt.append(ASSISTANT)
        if not names or len(names) > PICTURES:
            raise ValueError("Use 1 to 128 distinct images")
        if not handles and sum(i >= V for i in prompt) > PICTURES:
            raise ValueError("Use up to 128 source image positions")
        answer = []
        if self.answer is not None:
            if any(isinstance(x, int) and x not in names for x in self.answer.pieces):
                raise ValueError("Cannot supply an image absent from this message")
            answer = [*self.answer.words(lookup, names, handles), END]
        return Bound(tuple(prompt), tuple(answer), tuple(names))


@dataclass(frozen=True)
class Bound:
    prompt: tuple[int, ...]
    target: tuple[int, ...]
    objects: tuple[int, ...]

    @property
    def length(self):
        return len(self.prompt) + max(0, len(self.target) - 1)

    @property
    def positions(self):
        return tuple(i for i, k in enumerate(self.prompt) if k >= V)


def lexicon(codec, limit=32768):
    @lru_cache(maxsize=limit)
    def lookup(s):
        return tuple(codec.encode(s))

    return lookup


@dataclass(frozen=True)
class Envelope:
    message: Message
    images: Folio
    inputs: tuple

    def bind(self, joint, *, handles=False):
        record = self.message.bind(joint.alphabet.encode, handles=handles)
        if record.objects != tuple(range(len(self.images))):
            raise RuntimeError("Changed bank order")
        return record


def prepare(joint, value, question=None):
    """Read every mixed word through the actual carrier. Ignore external metadata."""
    if joint.static != LIMIT or joint.start != V:
        raise ValueError("Use the native alphabet")
    images = []
    shared = {}
    records = []

    def read(a):
        if isinstance(a, Tape):
            a = joint.read(a).cells
        if isinstance(a, str):
            a = joint.alphabet.spelling.render(a.encode())
        if not isinstance(a, Folio) or not a:
            raise ValueError("Supply a nonempty glyph stream")
        restored, record = joint.transfer(a)
        records.append(record)
        pieces = []
        text = []
        for g in restored.cells.cells:
            if g.text is not None:
                text.append(g.text)
                continue
            if text:
                pieces.append("".join(text))
                text.clear()
            key = (g.width, g.height, g.rgba)
            if key not in shared:
                shared[key] = len(images)
                images.append(g.anonymous())
            pieces.append(shared[key])
        if text:
            pieces.append("".join(text))
        return Line(tuple(pieces))

    first = read(value)
    msg = Message(read(question), first) if question is not None else Message(first)
    out = Envelope(msg, Folio(tuple(images)), tuple(records))
    out.bind(joint)
    return out


@dataclass(frozen=True)
class Realization:
    visual: Folio
    actions: tuple[int, ...]
    addresses: tuple[int, ...]
    valid_utf8: bool
    stop: str
    raw: str | None
    transfer: dict

    @property
    def projection(self):
        return self.visual.project()

    def receipt(self):
        return dict(
            actions=self.actions,
            addresses=self.addresses,
            valid_utf8=self.valid_utf8,
            stop=self.stop,
            carrier=self.visual.fingerprint,
            reply=self.transfer,
        )


def realize(joint, bank, actions, *, handles=False):
    """Recover raw actions before merging adjacent bytes and publishing the final image."""
    items = tuple(actions)
    if (
        any(
            isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= V + len(bank) or END < i < V
            for i in items
        )
        or END in items[:-1]
    ):
        raise ValueError("Invalid action, role tag or early stop")
    encoded = joint.code.pack(items)
    got = joint.code.recover(encoded)
    if got.ids != items or any(any(x) for x in got.errors):
        raise RuntimeError("Damaged action")
    cells = []
    hit = []
    words = bytearray()
    spelling = joint.alphabet.spelling
    valid = True
    raw = []

    def flush():
        nonlocal valid
        line = spelling.render(bytes(words))
        if spelling.bytes(line) != bytes(words):
            raise RuntimeError("Spelling changed an answer")
        try:
            raw.append(words.decode("utf-8"))
        except UnicodeDecodeError:
            valid = False
        cells.extend(line.cells)
        words.clear()

    for i in got.ids:
        if i == END:
            break
        if i < V:
            words.extend(joint.alphabet.words[i])
        else:
            if handles:
                raise ValueError("Handle model emitted an image action")
            flush()
            hit.append(i - V)
            raw.append("\ufffc")
            cells.append(bank.cells[i - V].anonymous())
    flush()
    text = "".join(raw) if valid else None
    if handles and valid:
        drawing = weave(text, spelling, Bank.empty().include(bank))
        hit = [item.address for item in drawing.inserted]
        cells = list(drawing.surface.cells)
    visible, receipt = joint.transfer(Folio(tuple(cells)))
    return Realization(
        visible.cells, items, tuple(hit), valid, "eos" if items[-1:] == (END,) else "cap", text, receipt
    )
