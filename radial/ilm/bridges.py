"""Small adapters for existing byte tokenizers and new readers of unnamed ink."""

from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import Callable

from ..stream_scroll import Address, integer
from .language import Pieces, Lens
from .tokens import partner_bytes, vocabulary


@dataclass(frozen=True)
class TokenBridge:
    """Keep fragments crossing a character boundary. Never ask a head for a token ID.

    Supply only the content vocabulary, in ID order. Empty slots can be
    reserved with None. An encoder must preserve literal bytes, even spaces.
    """

    words: tuple[bytes | None, ...]
    encode: Callable
    name: str = "external"

    def __post_init__(self):
        if (
            not isinstance(self.words, tuple)
            or not self.words
            or any(w is not None and (not isinstance(w, bytes) or not w) for w in self.words)
            or not callable(self.encode)
            or not isinstance(self.name, str)
            or not self.name
        ):
            raise ValueError("Supply a content byte table, encoder and name")

    @classmethod
    def native(cls):
        code = vocabulary()
        return cls(code.vocabulary, code.encode, "native")

    @classmethod
    def qwen(cls, file):
        """External Qwen3-VL tokenizer with its original merge ranks and no control tokens."""
        code = partner_bytes(str(file))
        return cls(code.words, code.encode, "qwen3-vl")

    def pieces(self, ids):
        ids = tuple(ids)
        if any(not integer(i) or not 0 <= i < len(self.words) or self.words[i] is None for i in ids):
            raise ValueError("Use only content IDs")
        return Pieces.external([self.words[i] for i in ids], kind=self.name)

    def project(self, source):
        """Return content IDs only after emission and only if the exact projection exists."""
        lens = source if isinstance(source, Lens) else source.projection
        text = lens.text
        if text is None:
            return None
        if not text:
            return ()
        ids = tuple(self.encode(text))
        if self.pieces(ids).text != text:
            raise ValueError("Tokenizer changed the original text")
        return tuple(map(int, ids))


@dataclass(frozen=True)
class SpanHead:
    """Inject a callable on pictures. It returns (start, exclusive stop, score).

    The input arguments are a question folio, a tuple of source glyphs and a
    mode. The caller selects one interval of 1 to 96 glyphs. We transport
    its address and recover the exact original pixels, without transcription.
    """

    choose: Callable

    def select(self, question, source, mode):
        from ..continuous_page import Selection

        left, end, score = self.choose(question, source, mode)
        if not integer(left) or not integer(end) or not isfinite(score):
            raise ValueError("Supply two integer endpoints and a finite score")
        address = Address(int(left), int(end) - int(left))
        return Selection(address.cells(source), address.pack(), address.left, float(score))
