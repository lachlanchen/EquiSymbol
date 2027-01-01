"""The text boundary is a sequence of physical addresses.

Only bytes 32..127 reach the run encoder. They stand for the 95 named English
tiles and the unnamed impression. The encoder cannot see roles or control IDs.
"""

from dataclasses import dataclass

from tokenizers import Tokenizer

from equisymbol.ink_translation import addresses as a

ALPHABET = 8288
PAD = a.START
MAX_OFFSET = 16


@dataclass(frozen=True)
class Run:
    keys: tuple[int, ...]
    letters: bytes
    # One source address for each recovered impression, in reading order.
    # Packed as position * 4096 + within-run offset * 128 + target address.
    addresses: tuple[int, ...]


class English:
    def __init__(self, table):
        self.tokenizer = Tokenizer.from_str(table["encoder"])
        self.spellings = [bytes.fromhex(w) for w in table["words"]]
        self.lookup = table["projection"]
        self.prefix = tuple(table["prefix"])
        self.suffix = tuple(table["suffix"])
        self.size = len(table["seed"])
        self.control = len(self.prefix) + len(self.suffix)
        if (
            len(self.lookup) != len(self.spellings)
            or min(self.lookup) < 2
            or max(self.lookup) >= self.size
        ):
            raise ValueError("Bad input table")
        self.parts = [
            tuple(
                128 * min(MAX_OFFSET, i) + (v - 30 if v < 127 else 0)
                for i, v in enumerate(w)
            )
            for w in self.spellings
        ]
        if not self.suffix or max(map(len, self.spellings)) > a.MAX_SOURCE:
            raise ValueError("Unexpected visual run")

    def action(self, raw, ids):
        if (
            not raw
            or len(raw) > a.MAX_SOURCE
            or b"".join(self.spellings[i] for i in ids) != raw
        ):
            raise ValueError("The source must round trip through the run table")
        prefix = len(self.prefix)
        keys = self.prefix + tuple(map(self.lookup.__getitem__, ids)) + self.suffix
        addresses = tuple(
            (p << 12) + j for p, i in enumerate(ids, prefix) for j in self.parts[i]
        )
        return Run(keys, raw, addresses)

    def encode(self, raw):
        return self.action(
            raw,
            self.tokenizer.encode(raw.decode("ascii"), add_special_tokens=False).ids,
        )

    def many(self, texts):
        views = self.tokenizer.encode_batch_fast(
            [x.decode("ascii") for x in texts], add_special_tokens=False
        )
        for y, t in zip(texts, views, strict=True):
            yield self.action(y, t.ids)


def fields(letters, old):
    """Keep every position. Break at the last sentence or white before either limit."""
    if not letters.strip() or not all(32 <= b <= 127 for b in letters):
        raise ValueError("No English ink or illegal address")
    i = 0
    while i < len(letters):
        if letters[i] == 32:
            i += 1
            continue
        last = min(len(letters), i + a.MAX_SOURCE)

        def stops():
            if last == len(letters):
                yield last
            spaces = [
                k for k in range(last, i, -1) if k < len(letters) and letters[k] == 32
            ]
            yield from (k for k in spaces if letters[k - 1] in b"?!." and k - i >= 32)
            yield from spaces
            yield from range(last, i, -1)

        for k in dict.fromkeys(stops()):
            v = letters[i:k].rstrip(b" ")
            u, _ = old.encode(v)
            if len(u) <= a.MAX_RUN:
                if old.unpack(u) != v:
                    raise ValueError("Source changed at a section break")
                yield i, i + len(v)
                i += len(v)
                break
        else:
            raise ValueError("An impression exceeds the camera capacity")
