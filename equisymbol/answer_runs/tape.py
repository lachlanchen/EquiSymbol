"""Reversible mark-to-run segmentation for the two input fields.

An unknown cell has one context address. Its source pixels stay in the paired
packet. The page writer cannot silently replace an unknown with punctuation.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from tokenizers import Tokenizer

from equisymbol.ink_translation.addresses import pixels, Surface
from equisymbol.paired_stream import PairedStrip
from equisymbol.phrase_ink.alphabet import (
    IM,
    TOKEN,
    DIRECTORY,
    MAX_WIDTH,
    MAX_MARKS,
    Alphabet,
)

CONTEXT = 1536
BARRIER = 1
TASK = (
    "Answer the question with the shortest exact quote from the passage in its original language. "
    "If the passage does not answer the question, return an empty reply. "
    "Do not explain.\n\nPassage:\n"
)
QUESTION = "\n\nQuestion:\n"
SOURCE = "0f96449fc0885049645d40292d783728942a3c155683ef510b4cf0b5c120aa92"
BANK = "5f9e1fa7f75ff51265fade8bacd8d2f2bf41f5f951cda69fee0531ce6d73f8c3"


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Unexpected glyph projection")
    return json.loads(raw)


def rotary(net):
    # Keep the original positional frequencies. Only the cache is longer.
    net.shape = replace(net.shape, max_steps=CONTEXT)
    net.geometry()
    return net


@dataclass(frozen=True)
class Example:
    page: tuple
    question: tuple
    line: tuple
    left: int
    right: int

    @property
    def within(self):
        return len(self.line) + MAX_MARKS <= CONTEXT

    def blocked(self):
        return dict(
            page=self.page.count(BARRIER), question=self.question.count(BARRIER)
        )


class Tape:
    def __init__(self, abc, ink, vocabulary):
        self.abc = abc
        self.ink = ink
        self.unknown = ink.destination["?"]
        # Never let text in a photograph inject a special control token.
        spec = dict(
            vocabulary, added_tokens=[], normalizer=None, truncation=None, padding=None
        )
        self.bpe = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
        self.lookup = {v[0]: k for k, v in enumerate(abc.seeds) if len(v) == 1}
        self.actions = {
            v[0]: k for k, v in enumerate(abc.seeds[: abc.count]) if len(v) == 1 and k
        }

        def control(text):
            ids = []
            for i, line in enumerate(text.split("\n")):
                if i:
                    ids.append(abc.suffix[1])
                if line:
                    ids.extend(self.compress(self.material(line)))
            return tuple(ids)

        self.prefix = (self.lookup[IM],) + control("user\n" + TASK)
        self.boundary = control(QUESTION)

    @classmethod
    def load(cls, assets, root=DIRECTORY):
        abc = Alphabet(checked(assets / "phrase-ink" / "alphabet.json", BANK))
        ink = Surface(
            checked(assets / "ink-translation" / "visual-runs.json", SOURCE)["grid"]
        )
        return cls(abc, ink, checked(root / "tokenizer.json", TOKEN))

    def observed(self, packet):
        sheet = PairedStrip.loads(packet)
        return tuple(
            self.ink.inverse.get(pixels(x), BARRIER) for x in sheet.reading.cells
        )

    def material(self, text):
        # The course uses exactly the same visual identities as an opened stream.
        return tuple(self.ink.destination.get(x, BARRIER) for x in text)

    def fallback(self, cells):
        i = 0
        while i < len(cells):
            for n in range(min(MAX_WIDTH, len(cells) - i), 0, -1):
                k = self.abc.indices.get(cells[i : i + n])
                if k is not None:
                    yield k
                    i += n
                    break
            else:
                raise ValueError("Missing singleton")

    def compress(self, marks):
        cells = tuple(self.unknown if k == BARRIER else k for k in marks)
        if not cells or min(cells) < 2 or max(cells) >= len(self.ink.names):
            raise ValueError("Invalid glyph field")
        # Preserve every admitted ordinary merge. A byte fragment of a CJK
        # mark and any oversized merge are encoded from their original cells.
        label = "".join(self.ink.names[k] for k in cells)
        encoded = self.bpe.encode(label, add_special_tokens=False)
        out = []
        i = 0
        for key, (a, b) in zip(encoded.ids, encoded.offsets, strict=True):
            k = self.actions.get(key)
            if a < i or k is None or self.abc.paths[k] != cells[a:b]:
                continue
            if a > i:
                out.extend(self.fallback(cells[i:a]))
            out.append(k)
            i = b
        if i < len(cells):
            out.extend(self.fallback(cells[i:]))
        if tuple(v for k in out for v in self.abc.paths[k]) != cells:
            raise ValueError("Lossy glyph segmentation")
        return tuple(out)

    def example(self, page, question):
        left, right = self.compress(page), self.compress(question)
        line = self.prefix + left + self.boundary + right + self.abc.suffix
        return Example(tuple(page), tuple(question), line, len(left), len(right))

    def inspect(self, page, question):
        return self.example(self.observed(page), self.observed(question))
