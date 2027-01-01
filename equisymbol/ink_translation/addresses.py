"""Run parsing and next-mark actions keyed by the pixels of the portable reader.

There is no text reconstruction step between a camera packet and segmentation.
The integer range for the 95 Latin ink addresses follows the historical reader's
display order offset by 32. An arbitrary source crop remains in the packet.
"""

from functools import lru_cache
from hashlib import sha256
import math
import re
import unicodedata

from equisymbol.paired_stream import PairedStrip
from equisymbol.visual_grid import Grid
from radial.stream_folio import Folio

STEM, HANS, END, UNKNOWN = range(4)
START, STOP = 0, 1
SPACE, LOST = 32, 127
MAX_SOURCE = 240
MAX_RUN = 96
MAX_REPLY = 112
LIMIT = 128

COMMON = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "‛": "'",
        "„": '"',
        "‐": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "−": "-",
        "‑": "-",
        "…": "...",
        "\u200b": "",
        "\ufeff": "",
        "\u00ad": "",
    }
)


def printed(s):
    return " ".join(unicodedata.normalize("NFKC", s).translate(COMMON).split())


def destination(s):
    return " ".join(unicodedata.normalize("NFC", s).translate(COMMON).split())


def pixels(v):
    return v.width, v.height, sha256(v.rgba).digest()


class Surface:
    def __init__(self, grid):
        layout = Grid.create(grid)
        keys = [layout.codes[chr(i)] for i in range(32, 127)]
        keys.extend(i for i in range(96, len(layout.keys)) if i != layout.escape)
        assert len(keys) == 8286 and len(set(keys)) == 8286
        self.names = ["", ""] + [layout.keys[k] for k in keys]
        self.picture = [None, None] + [layout.glyphs[k] for k in keys]
        self.destination = {x: i for i, x in enumerate(self.names) if i >= 2}
        self.inverse = {pixels(x): i for i, x in enumerate(self.picture) if i >= 2}
        assert len(self.destination) == len(self.inverse) == len(keys)
        self.ascii = {
            pixels(v): i + 30 for i, v in enumerate(self.picture) if 2 <= i < 97
        }

    def address(self, cell):
        return self.inverse[pixels(cell)]

    def english(self, field):
        data = bytes(self.ascii.get(pixels(x), LOST) for x in field.cells)
        return b" ".join(data.split())

    def chinese(self, word):
        try:
            return [self.destination[x] for x in word]
        except KeyError as exc:
            raise ValueError("A target mark has no image address") from exc

    def mark(self, k):
        if not 2 <= k < len(self.picture):
            raise ValueError("Stops and padding do not have pictures")
        image = self.picture[k]
        if self.address(image) != k:
            raise ValueError("Mismatched next mark")
        return image

    def packet(self, addresses):
        strip = Folio(tuple(self.mark(int(k)) for k in addresses))
        if not strip.cells:
            return None
        return PairedStrip(strip, strip).eqr

    def reopen(self, blob):
        packet = PairedStrip.loads(blob)
        if packet.original.fingerprint != packet.reading.fingerprint:
            raise ValueError("Writer packet must contain exactly the committed ink")
        return [self.address(x) for x in packet.reading.cells]

    def display(self, blob):
        return "".join(self.names[i] for i in self.reopen(blob))


class Runs:
    """Unigram Viterbi on address strings. Right endpoints are exclusive.

    Whitespace belongs to the next word. One leading white is implicit and
    carries a separate coordinate. A lower final dictionary index breaks
    exact ties. No run may cross a space inside its layout.
    """

    def __init__(self, records):
        self.trie = {}
        self.size = 4
        self.alphabet = []
        for ids, score, prior in records:
            glyphs = bytes(ids)
            if not glyphs or SPACE in glyphs[1:] or not math.isfinite(score):
                raise ValueError("Expected a nonempty finite run")
            node = self.trie
            for x in glyphs:
                if not 32 <= x < 127:
                    raise ValueError("Unregistered glyph in vocabulary")
                node = node.setdefault(x, {})
            if None in node:
                raise ValueError("Duplicate visual run")
            node[None] = (score, self.size)
            self.alphabet.append(glyphs)
            self.size += 1
        for i in range(32, 127):
            if None not in self.trie.get(i, {}):
                raise ValueError(f"No single-mark path at {i}")
        self.maximal = lru_cache(maxsize=131072)(self.parse)

    def parse(self, word):
        n = len(word)
        best = [None] * (n + 1)
        best[0] = (0.0, 0, 0)
        for start, raw in enumerate(word):
            cost = best[start][0]
            if raw == LOST:
                best[start + 1] = (cost - 100.0, -UNKNOWN, start)
                continue
            node = self.trie
            for stop in range(start + 1, n + 1):
                node = node.get(word[stop - 1])
                if node is None:
                    break
                if None in node:
                    value, number = node[None]
                    candidate = (cost + value, -number, start)
                    if best[stop] is None or candidate > best[stop]:
                        best[stop] = candidate
        result = []
        while n:
            _, label, pos = best[n]
            result.append((-label, pos, n))
            n = pos
        return tuple(reversed(result))

    def encode(self, source):
        if (
            not isinstance(source, bytes)
            or not source.strip()
            or len(source) > MAX_SOURCE
        ):
            raise ValueError("Use one short English sentence, up to 240 marks")
        answer = [HANS]
        spans = [(-1, -1)]
        for m in re.finditer(rb" [^ ]+", b" " + source):
            offset = m.start() - 1
            for k, left, right in self.maximal(m.group()):
                answer.append(k)
                spans.append((max(0, left + offset), right + offset))
        return answer + [END], spans + [(len(source), len(source))]

    def unpack(self, keys):
        if keys[0] != HANS or keys[-1] != END:
            raise ValueError("Incomplete English run sequence")
        sequence = b"".join(
            self.alphabet[k - 4] if k != UNKNOWN else bytes([LOST]) for k in keys[1:-1]
        )
        if not sequence.startswith(b" "):
            raise ValueError("Expected leading paper")
        return sequence[1:]
