"""One pixel-first intermediate for the native and partner alphabets.

Each maximal run of canonically legible glyphs can cross a standard tokenizer.
Other glyphs travel by address in a small, request-local bank. No role or
guessed transcription can turn an image into an instruction. This layer has
no learned table and neither extends nor calls the language model's embedding.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from struct import pack

from .stream_actions import Alphabet, Unmapped
from .stream_folio import Glyph, Folio, PIXELS
from .stream_factor_code import Factors
from .stream_codec import LIMIT


@dataclass(frozen=True)
class Tape:
    """Mixed words in a balanced address space, plus each distinct new raster once."""

    vocab: str
    bank: Folio
    bank_hash: str
    words: bytes
    surface_hash: str


@dataclass(frozen=True)
class Readback:
    cells: Folio
    addresses: tuple[int, ...]
    errors: tuple[tuple[int, int], ...]
    # At each unencoded cell, store (source cell number, local bitmap number).
    objects: tuple[tuple[int, int], ...]


class Joint:
    """The public alphabet has a role-free gap before the first dynamic symbol.

    Addresses >= start are meaningful only with the accompanying bank. Passing
    mixed addresses into either backbone as ordinary token IDs is an error.
    The shape side is constant under bank edits for a fixed lexical vocabulary.
    """

    def __init__(self, alphabet: Alphabet):
        self.alphabet = alphabet
        self.static = len(alphabet.words)
        self.start = 16384 * ((self.static + alphabet.roles + 16383) // 16384)
        self.code = Factors(self.start + LIMIT)
        h = hashlib.sha256(b"equisymbol/mixed/1")
        h.update(pack("<II", self.start, self.static))
        for piece in alphabet.words:
            h.update(pack("<I", len(piece)))
            h.update(piece)
        self.vocab = h.hexdigest()

    def known(self, cell: Glyph):
        """A full character recognized from the printed pixels alone."""
        if cell.width != 32 or cell.height != 32:
            return None
        try:
            word = self.alphabet.spelling.read(cell.rgba).decode("utf-8")
        except (Unmapped, UnicodeDecodeError):
            return None
        # Reject escapes of characters already drawn in the shared palette.
        if len(word) != 1 or self.alphabet.spelling.cell(word).rgba != cell.rgba:
            return None
        return word

    def encode(self, visual: Folio):
        if not isinstance(visual, Folio):
            raise TypeError("Supply the visible glyphs")
        if sum(c.width * c.height for c in visual.cells) > 2 * PIXELS:
            raise ValueError("Split a dense tape")
        fixed = []
        pool = []
        pos = {}
        seq = []

        def end():
            if fixed:
                seq.extend(self.alphabet.encode("".join(fixed)))
                fixed.clear()

        for v in visual.cells:
            c = self.known(v)
            if c is not None:
                fixed.append(c)
            else:
                end()
                key = (v.width, v.height, v.rgba)
                if key not in pos:
                    pos[key] = len(pool)
                    pool.append(v.anonymous())
                seq.append(self.start + pos[key])
        end()
        bank = Folio(tuple(pool))
        return Tape(self.vocab, bank, bank.fingerprint, self.code.pack(seq), visual.fingerprint)

    def read(self, tape: Tape):
        """Verify the spelling, bank order, raw output pixels and bounded correction."""
        if not isinstance(tape, Tape) or tape.vocab != self.vocab:
            raise ValueError("Unrelated visual vocabulary")
        if sum(c.width * c.height for c in tape.bank.cells) > 2 * PIXELS:
            raise ValueError("Split a dense bank")
        if tape.bank.fingerprint != tape.bank_hash:
            raise ValueError("Wrong local glyphs")
        got = self.code.recover(tape.words)
        run = []
        cells = []
        expected = 0
        objects = []
        keys = set()

        def end():
            if not run:
                return
            data = b"".join(self.alphabet.words[i] for i in run)
            if len(data) > 4 * (LIMIT - len(cells)):
                raise ValueError("Visual tape too long")
            s = data.decode("utf-8")
            if tuple(run) != self.alphabet.encode(s):
                raise ValueError("Noncanonical word break")
            if len(s) + len(cells) > LIMIT:
                raise ValueError("Visual tape too long")
            cells.extend(self.alphabet.spelling.render(data).cells)
            run.clear()

        for addr in got.ids:
            if addr < self.static:
                run.append(addr)
                continue
            end()
            k = addr - self.start
            if k < 0 or k > expected or k >= len(tape.bank):
                raise ValueError("Invalid or reserved symbol")
            obj = tape.bank.cells[k].anonymous()
            if k == expected:
                key = (obj.width, obj.height, obj.rgba)
                if key in keys or self.known(obj) is not None:
                    raise ValueError("Repeated or canonically spelt visual address")
                keys.add(key)
                expected += 1
            if len(cells) >= LIMIT:
                raise ValueError("Visual tape too long")
            objects.append((len(cells), k))
            cells.append(obj)
        end()
        if len(tape.bank) != expected:
            raise ValueError("Unused bank entries")
        if sum(c.width * c.height for c in cells) > 2 * PIXELS:
            raise ValueError("Split a dense tape")
        out = Folio(tuple(cells))
        if out.fingerprint != tape.surface_hash:
            raise ValueError("Recovered sequence differs from supplied ink")
        return Readback(out, got.ids, got.errors, tuple(objects))

    def transfer(self, cells):
        tape = self.encode(cells)
        reply = self.read(tape)
        if len(cells) != len(reply.cells) or any(
            (a.width, a.height, a.rgba) != (b.width, b.height, b.rgba)
            for a, b in zip(cells.cells, reply.cells.cells, strict=True)
        ):
            raise RuntimeError("Ambiguous visual carrier")
        return reply, dict(
            vocab=tape.vocab,
            bank=tape.bank_hash,
            sha256=tape.surface_hash,
            words=hashlib.sha256(tape.words).hexdigest(),
            cells=len(cells),
            dynamic_start=self.start,
            factor_width=self.code.side,
            actions=len(reply.addresses),
            objects=reply.objects,
            distinct=len(tape.bank),
            wire_bytes=len(tape.words),
            rgba_bytes=sum(len(c.rgba) for c in tape.bank.cells),
            corrections=sum(int(a) + int(b) for a, b in reply.errors),
        )
