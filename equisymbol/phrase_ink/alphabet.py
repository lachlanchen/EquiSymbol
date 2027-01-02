"""An address is a tuple of visible ink cells. The empty run ends the answer."""

from pathlib import Path
from tokenizers import Tokenizer

REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
DIRECTORY = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots"
    / REVISION
)
TOKEN = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
INDEX = "d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c"
CONFIG = "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba"
INSTRUCTION = "请将以下英文原文翻译成简体中文。保留数字、名称和事实，只输出译文。"
MAX_WIDTH = 16
MAX_MARKS = 128
EOS = 151645
IM = 151644


class Alphabet:
    def __init__(self, table):
        self.prefix = tuple(table["prefix"])
        self.suffix = tuple(table["suffix"])
        self.lookup = tuple(table["input"])
        self.reader = Tokenizer.from_str(table["reader"])
        self.spell = tuple(bytes.fromhex(x) for x in table["spell"])
        self.paths = tuple(tuple(path) for path in table["paths"])
        self.seeds = tuple(tuple(x) for x in table["seeds"])
        self.indices = {k: i for i, k in enumerate(self.paths)}
        self.width = len(self.seeds)
        self.count = len(self.paths)
        if not (
            self.indices.get(()) == 0
            and self.seeds[0] == (EOS,)
            and all(
                1 <= len(v) <= MAX_WIDTH and all(2 <= j < 8288 for j in v)
                for v in self.paths[1:]
            )
            and self.count == len(self.indices) <= self.width
            and all((j,) in self.indices for j in range(2, 8288))
            and len(self.lookup) == len(self.spell)
            and max((*self.lookup, *self.prefix, *self.suffix)) < self.width
        ):
            raise ValueError("Missing or ambiguous visual run")

    def read(self, raw):
        # The English side uses glyphs converted to a single byte each.
        if not raw or not all(32 <= c <= 127 for c in raw) or len(raw) > 240:
            raise ValueError("Use one to 240 observed source marks")
        parts = self.reader.encode(raw.decode("ascii"), add_special_tokens=False).ids
        if b"".join(self.spell[k] for k in parts) != raw:
            raise ValueError("The run compressor changed the original marks")
        return self.prefix + tuple(self.lookup[i] for i in parts) + self.suffix

    def feedback(self, surface, i):
        if not 0 < i < self.count:
            raise ValueError("Expected a written run")
        pixels = tuple(surface.mark(k) for k in self.paths[i])
        cells = tuple(surface.address(g) for g in pixels)
        return self.indices[cells], cells

    def recover(self, surface, packet, widths):
        marks = surface.reopen(packet) if packet else []
        actions = []
        pos = 0
        for size in widths:
            if not 1 <= size <= MAX_WIDTH or pos + size > len(marks):
                raise ValueError("Incomplete glyph run")
            actions.append(self.indices[tuple(marks[pos : pos + size])])
            pos += size
        if pos != len(marks):
            raise ValueError("Trailing marks")
        return actions
