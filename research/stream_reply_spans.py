"""Read complete question images and transient visual response programs from the original tapes."""

from pathlib import Path
import ctypes as ct
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from safetensors.numpy import load_file

from research import stream_visual_dialogue as d
from research.stream_legend import sha, read

RULE = "8fb93c7ba38d067f21fa58a8533616351738c9cd55ea81587c53cc5f82167075"
INDEX = "db3259f6302e2dbdb9cd66b9ac571d126c8a271d9376d59ad8ff59a82b6dd203"
HERE = d.HERE / "programs"
PROTOCOL = d.PUBLIC / "actions.md"
SOURCE = Path("research/stream_reply_spans.cpp")
CARD = d.PUBLIC / "programs.json"
FIELDS = ("steps", "paint", "select", "lifted", "outside_draw", "outside_lift", "longest", "structural")
DRAW, LIFT, HALT, FIND, BREAK, IGNORE = range(6)


def compile_source():
    with TemporaryDirectory(prefix="eq-motion-") as temp:
        f = Path(temp) / "plan.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(SOURCE), "-o", str(f)], check=True
        )
        lib = ct.CDLL(str(f))
        binary = sha(f)
    v, k = ct.c_void_p, ct.c_uint32
    lib.align_one.argtypes = [v, k, k, v, v, v]
    lib.align_one.restype = ct.c_int
    lib.programs.argtypes = [v, k, v, k, v, k, v, v, k, k, v, v]
    lib.programs.restype = ct.c_int
    return lib, binary


def certify(pin, code=True):
    if not __debug__ or sha(CARD) != pin or sha(PROTOCOL) != RULE or sha(d.ROWS) != INDEX:
        raise ValueError("Verify the measured dialogue programs")
    data = read(CARD)
    for p, expected in data["code"].items() if code else []:
        # The replay tool may later bind an inference checkpoint for its own
        # default. No restoration function is called by the training loader.
        if p == "radial/stream_page_fill.py":
            continue
        if sha(p) != expected:
            raise ValueError("Preparation code changed")
    if any(sha(HERE / p) != v for p, v in data["files"].items()):
        raise ValueError("Program table or visual observations changed")
    return data


def alphabet():
    if sha(d.TYPED) != d.ORIGINAL:
        raise ValueError("Verify observation table")
    keys = load_file(d.TYPED)["keys"]
    related = np.zeros(d.END, dtype="u1")
    related[keys[:34840]] = 1
    return keys, related


def check(impression):
    if impression.shape != (d.END,):
        raise ValueError("Need a complete coverage table")
    return d.array(impression, "u1")


class Teacher:
    def __init__(self, known):
        check(known)
        self.known = known
        self.lib, self.binary = compile_source()

    def one(self, prompt, answer):
        if (
            not 0 < len(prompt) < 65536
            or not 0 < len(answer) < 65536
            or min(min(prompt), min(answer)) < 0
            or max(max(prompt), max(answer)) > d.PAD
        ):
            raise ValueError("Expect nonempty source and reply")
        w = np.array([*prompt, *answer], dtype="<u4")
        out = np.empty((len(answer), 4), dtype="<i4")
        stats = np.empty(len(FIELDS), dtype="<u4")
        n = self.lib.align_one(
            w.ctypes.data,
            len(prompt),
            len(answer),
            check(self.known),
            out.ctypes.data,
            stats.ctypes.data,
        )
        if not 0 < n <= len(out) or n != stats[0]:
            raise ValueError("Incomplete response")
        return out[:n].tolist(), stats.tolist()

    def independent(self, x, y):
        """Slow occurrence traversal, for checking. x and y are full, unpadded scalar lists."""
        k = 0
        result = []
        out = []
        while k < len(y):
            value = y[k]
            if value >= d.END:
                result.append([{d.END: HALT, d.END + 8: BREAK, d.END + 12: FIND}[value], 0, 0, 0])
                out.append(value)
                k += 1
                continue
            end = k
            while y[end] < d.END:
                end += 1
            positions = [a for a, v in enumerate(x) if v == value]
            best = 0
            for a in positions:
                n = 0
                while k + n < end and x[a + n] == y[k + n]:
                    n += 1
                if n > best:
                    first = a
                    best = n
            if best and (
                ((not k or y[k - 1] >= d.END) and k + best == end)
                or not self.known[value]
                or best >= 4
                or (best > 1 and not "".join(map(chr, y[k : k + best])).isascii())
            ):
                out.extend(x[first : first + best])
                result.append([LIFT, 0, first, first + best - 1])
                k += best
            else:
                out.append(value)
                result.append([DRAW, value, 0, 0])
                k += 1
        if out != y:
            raise ArithmeticError("Alignment did not recover the observed reply")
        return result


class ProgramReader(Teacher):
    def __init__(self, tokens, known, archive=None):
        super().__init__(known)
        self.archive = archive or d.Archive()
        self.tokens = tokens
        d.array(tokens, "<u2")

    def pack(self, items, s=0, t=0):
        """Return counts with no canvas, otherwise the transducer's inputs and supervision."""
        if not (
            s == t == 0 or (0 < min(s, t) <= max(s, t) < 65536 and (s + 4 * t) * len(items) < 32 * 2**20)
        ):
            raise ValueError("Expected small padded extents")
        a = self.archive
        n = len(items)
        info = np.empty((n, len(FIELDS)), dtype="<u4") if not s else None
        x = np.empty((n, s), dtype="<i4") if s else None
        plan = np.empty((n, t, 4), dtype="<i4") if s else None
        ret = self.lib.programs(
            a.table,
            a.stride,
            d.array(self.tokens, "<u2"),
            len(self.tokens),
            d.array(items, d.ITEM),
            n,
            check(self.known),
            None if s else info.ctypes.data,
            s,
            t,
            x.ctypes.data if s else None,
            plan.ctypes.data if s else None,
        )
        if ret:
            raise ValueError(f"Invalid physical program ({ret})")
        return (x, plan) if s else info


def codes(indices, part):
    rows = np.load(d.HERE / (part + ".npy"), mmap_mode="r", allow_pickle=False)
    return rows[indices]
