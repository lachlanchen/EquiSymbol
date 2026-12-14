"""Reconstruct direct illustrated requests, without use of the partner's neural weights."""

from pathlib import Path
import ctypes as ct
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from radial.stream_actions import Alphabet
from research import stream_reply_spans as teacher
from research import stream_visual_dialogue as d
from research.stream_legend import ROOT, EVIDENCE, sha, read

PUBLIC = d.PUBLIC / "illustrations"
HERE = d.HERE / "illustrations"
RULE = "4ba37f5591e9f847ecf609d6ffbf4144fe216f5d5c4e57a68f7788005f184584"
ORIGINAL = "35520bd7aa3690ed6e308d1dee502ee7e515151f06af17c12055943008c94512"
SOURCE = EVIDENCE / "glyph-dialogue/training.json"
HOME = ROOT / "glyph-dialogue/training"
CODE = Path("research/stream_reply_illustrations.cpp")
OUT = PUBLIC / "drawings.json"
TEXT, OPEN, CLOSE, FIRST = 151643, 151644, 151645, 163840


def material():
    if not __debug__ or sha(PUBLIC / "source.md") != RULE or sha(SOURCE) != ORIGINAL:
        raise ValueError("Use the sealed illustrated training corpus")
    original = read(SOURCE)
    for p, h in original["assets"].items():
        if sha(HOME / p) != h:
            raise ValueError("Changed illustrated asset")
    return original


def certify(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Need the terminal illustrated census")
    info = read(OUT)
    if (
        info["training"] != ORIGINAL
        or info["protocol"] != RULE
        or any(sha(HERE / k) != h for k, h in info["files"].items())
    ):
        raise ValueError("Changed supplemental material")
    for p, h in info["bindings"].items():
        if sha(p) != h:
            raise ValueError("Program inputs differ")
    return info


def compiler():
    with TemporaryDirectory(prefix="eq-edition-") as temp:
        f = Path(temp) / "book.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(CODE), "-o", str(f)], check=True
        )
        lib = ct.CDLL(str(f))
        binary = sha(f)
    v, k = ct.c_void_p, ct.c_uint32
    lib.atlas.argtypes = [v] * 6 + [k] * 3 + [v, v, k, v, v, k, k, v, v]
    lib.atlas.restype = ct.c_int
    return lib, binary


def compact(index, direct, words):
    """Remove only the known, structural wrapper. The intact user field is visualized."""
    header = [OPEN, *words.encode("user\n")]
    divide = [CLOSE, *words.encode("\n"), OPEN, *words.encode("assistant\n")]
    size = np.array(index["direct_question"], dtype=np.int64)
    replies = np.array(index["direct_answer"], dtype=np.int64)
    offsets = np.array(index["direct_start"], dtype=np.int64)
    if not (
        np.array_equal(np.cumsum(size + replies), np.r_[offsets[1:], len(direct)])
        and offsets[0] == 0
        and np.min(size) > len(header) + len(divide)
        and np.min(replies) > 1
    ):
        raise ValueError("Lengths do not tile the training ledger")
    marked = np.ones(len(direct), dtype=bool)
    for positions, expected in [
        (offsets, header),
        (offsets + size - len(divide), divide),
        (offsets + size + replies - 1, [CLOSE]),
    ]:
        for j, code in enumerate(expected):
            if not np.all(direct[positions + j] == code):
                raise ValueError("Unexpected dialogue event")
            marked[positions + j] = False
    rows = np.column_stack(
        (
            offsets - np.arange(len(index)) * (len(header) + len(divide) + 1),
            size - len(header) - len(divide),
            replies - 1,
            index["object"],
            index["distinct"],
        )
    ).astype("<u4", order="C")
    return rows, direct[marked]


def addresses(n, keys):
    # Codes used only by this loader, never presented to the visual model.
    # Include both sets of ordinary text in the exclusion even at unprinted keys.
    used = np.zeros(d.END, dtype=bool)
    used[keys] = True
    for part in ("fit", "dev"):
        counts = np.load(d.HERE / (part + "-counts.npy"), mmap_mode="r", allow_pickle=False)
        used |= counts[:, : d.END].any(0)
    private = np.flatnonzero(~used[0xF0000:])[:n] + 0xF0000
    if len(private) != n:
        raise ArithmeticError("Not enough unused local keys")
    return private.astype("<u4")


class Reader:
    def __init__(self, words, alias, direct, objects, frequent):
        self.words = words
        if len(words) != TEXT or not all(words) or sum(map(len, words)) >= 2**32:
            raise ValueError("Use the immutable storage decoder")
        self.bytes = b"".join(words)
        self.offset = np.cumsum([0, *map(len, words)], dtype="<u4")
        self.targets = alias
        self.direct = direct
        self.objects = objects
        self.vis = np.zeros(d.END, dtype="u1")
        self.vis[alias] = 1
        if self.vis.sum() != len(alias) or frequent[alias].any():
            raise ValueError("Require disjoint, nonprinting addresses")
        self.freq = frequent
        self.lib, self.binary = compiler()

    def pack(self, items, s=0, t=0):
        n = len(items)
        if items.shape != (n, 5) or not (
            s == t == 0 or (0 < min(s, t) <= max(s, t) < 65536 and (s + 4 * t) * n < 32 * 2**20)
        ):
            raise ValueError("Wrong batch capacity")
        stats = np.empty((n, 10), dtype="<u4") if not s else None
        totals = np.zeros((2, d.END), dtype="<u4") if not s else None
        x = np.empty((n, s), dtype="<i4") if s else None
        y = np.empty((n, t, 4), dtype="<i4") if s else None
        args = [
            self.bytes,
            d.array(self.offset, "<u4"),
            d.array(self.targets, "<u4"),
            d.array(self.direct, "<u4"),
            teacher.check(self.vis),
            d.array(self.objects, "<u4"),
            len(self.direct),
            len(self.objects),
            len(self.targets),
            teacher.check(self.freq),
            d.array(items, "<u4", 2),
            n,
        ]
        ret = self.lib.atlas(
            *args,
            None if s else stats.ctypes.data,
            None if s else totals.ctypes.data,
            s,
            t,
            x.ctypes.data if s else None,
            y.ctypes.data if s else None,
        )
        if ret:
            raise ValueError(f"Illegal direct program {ret}")
        return (x, y) if s else (stats, totals)

    def reference(self, row):
        p, a, b, bank, n = map(int, row)
        ids = self.targets[self.objects[bank : bank + n]]

        def body(tokens):
            # Strict whole-field UTF8, independent of incremental C++ codec.
            return list(
                map(
                    ord,
                    b"".join(
                        self.words[j] if j < TEXT else chr(int(ids[j - FIRST])).encode()
                        for j in tokens.tolist()
                    ).decode(),
                )
            )

        x = [d.END + 1, d.END + 2, *body(self.direct[p : p + a]), d.END, d.END + 3]
        y = [*body(self.direct[p + a : p + a + b]), d.END]
        return x, y


def load():
    original = material()
    keys, frequent = teacher.alphabet()
    index = np.load(HOME / "index.npy", allow_pickle=False)
    objects = np.fromfile(HOME / "objects", dtype="<u4")
    if len(index) != original["requests"] or len(index) != 129440 or int(objects.max()) != 55828:
        raise ArithmeticError("Not the original rows")
    direct = np.memmap(HOME / "direct", "<u4", "r")
    alphabet = Alphabet.qwen(None)
    rows, content = compact(index, direct, alphabet)
    ids = addresses(55829, keys)
    return Reader(alphabet.words, ids, content, objects, frequent), rows, index
