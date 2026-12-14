"""A single-core visual quotation kernel. No Torch, character IDs or OCR required.

The caller may compile once at installation and pass the resulting trusted
ctypes library object. By default, compile only inside a private temporary
directory and hold the mappings in memory for the process lifetime.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import ctypes as ct
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from types import MappingProxyType
from typing import NamedTuple

import cv2
import numpy as np
from safetensors.numpy import load_file

from .stream_edges import Edges
from .stream_folio import Glyph, Folio

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FOLDER = Path("evidence/stream-v1/page-encoder/glance")
BAND = 96
MAX = 960
PARAMETERS = 381666
FLAGS = [
    "-fPIC",
    "-shared",
    "-std=c++17",
    "-O3",
    "-mavx2",
    "-mfma",
    "-ffp-contract=off",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-Wall",
    "-Wextra",
    "-Werror",
]
SOURCES = (HERE / "stream_glance_cpu.cpp", HERE / "stream_thumbnail.cpp")
LEVELS = np.asarray(np.arange(256, dtype="f") / 255, dtype="<f2").astype("<f4")
LEVELS.setflags(write=False)


def digest(f):
    h = sha256()
    with Path(f).open("rb") as fp:
        while buf := fp.read(1 << 20):
            h.update(buf)
    return h.hexdigest()


def build(path):
    if Path(path).exists() or Path(path).is_symlink():
        raise FileExistsError(path)
    subprocess.run(["g++", *FLAGS, *map(str, SOURCES), "-lmvec", "-lm", "-o", str(path)], check=True)
    return digest(path)


class Library:
    def __init__(self, path, pin):
        f = Path(path).resolve()
        if not pin or digest(f) != pin:
            raise ValueError("Changed user-installed CPU library")
        flags = Path("/proc/cpuinfo").read_text().split("flags", 1)[1].splitlines()[0].split()
        if "avx2" not in flags or "fma" not in flags:
            raise RuntimeError("The optional fast kernel requires AVX2 and FMA")
        self.code = ct.CDLL(str(f))
        self.digest = pin
        self.bytes = f.stat().st_size
        self.compile_seconds = 0.0
        i, p = ct.c_int, ct.c_void_p
        self.code.dimensions.argtypes = []
        self.code.dimensions.restype = i
        self.code.glance.argtypes = [p, i, p, i, i, p, i, i, p, i, p, i]
        self.code.glance.restype = i
        for op in [self.code.prepare, self.code.pool]:
            op.argtypes = [p, i, i, i, p]
            op.restype = i


@lru_cache(maxsize=1)
def native():
    with TemporaryDirectory(prefix="four-cell-") as folder:
        f = Path(folder) / "reader.so"
        t = perf_counter()
        value = Library(f, build(f))
        value.compile_seconds = perf_counter() - t
        return value


def packed(state):
    expected = set()
    data = []

    def get(name, *shape):
        expected.add(name)
        v = state[name]
        if v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError(f"Malformed {name}")
        return v

    def layer(name, k, n, *, bias=False):
        pad = (-n) % 16
        x = get(name + ".weight", n, k)
        data.append(np.pad(x, ((0, pad), (0, 0))).reshape(-1, 16, k).transpose(0, 2, 1))
        if bias:
            data.append(np.pad(get(name + ".bias", n), (0, pad)))

    def norm(name, n, bias=True):
        data.append(get(name + ".weight", n))
        if bias:
            data.append(get(name + ".bias", n))

    layer("field.eye.0", 256, 96, bias=True)
    layer("field.eye.2", 96, 32, bias=True)
    norm("field.eye.3", 32)
    data.append(get("field.special.weight", 4, 32)[1])
    data.append(get("field.phase", 3, 128))
    for j in range(2):
        pre = f"field.blocks.{j}."
        norm(pre + "first", 128, False)
        layer(pre + "qkv", 128, 384)
        layer(pre + "mix", 128, 128)
        norm(pre + "second", 128, False)
        layer(pre + "gate", 128, 448)
        layer(pre + "contract", 224, 128)
    norm("field.norm", 128)
    layer("field.split", 128, 256)
    layer("field.detail", 96, 64)
    norm("field.output", 64)
    layer("early", 18, 32)
    layer("late", 18, 64)
    norm("ends.0", 64)
    layer("ends.1", 64, 64, bias=True)
    layer("ends.4", 64, 66, bias=True)
    data.append(get("length", BAND))
    if set(state) != expected or sum(x.size for x in state.values()) != PARAMETERS:
        raise ValueError("Unexpected state")
    step = np.asarray([10000.0 ** (-i / 16) for i in range(16)], dtype="f")
    phase = np.arange(256, dtype="f")[:, None] * step
    data.extend([np.concatenate([np.cos(phase), np.sin(phase)], axis=1)])
    result = np.concatenate([x.ravel() for x in data])
    result.setflags(write=False)
    return result


def _field(gray):
    n = gray.size
    edge = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    lo, hi = np.partition(gray.ravel(), [n // 100, n - 1 - n // 100])[
        [n // 100, n - 1 - n // 100]
    ].astype("f")
    diff = (hi - gray.astype("f")) if np.median(edge) > 127 else (gray.astype("f") - lo)
    return np.rint(diff.clip(0) * (255 / max(hi - lo, 32))).clip(0, 255).astype("f") / 255


def _fallback(g):
    from PIL import Image

    rgba = g.original()
    im = Image.new("L", rgba.size, 255)
    im.paste(rgba.convert("L"), mask=rgba.getchannel("A"))
    ink = _field(np.asarray(im))
    h, w = ink.shape
    d = max(w, h)
    a, b = max(1, round(40 * w / d)), max(1, round(40 * h / d))
    patch = cv2.resize(ink, (a, b), interpolation=cv2.INTER_AREA if d > 40 else cv2.INTER_LINEAR)
    y, x = (48 - b) // 2, (48 - a) // 2
    out = np.zeros((48, 48), "u1")
    out[y : y + b, x : x + a] = np.rint(patch.clip(0, 1) * 255)
    return ((out.reshape(16, 3, 16, 3).sum(axis=(1, 3), dtype=np.uint16) + 4) // 9).reshape(256)


def planes(lib, letters):
    if not 1 <= len(letters) <= MAX:
        raise ValueError("Expected a bounded set of glyphs")
    out = np.empty((len(letters), 256), "u1")
    groups = defaultdict(list)
    for i, g in enumerate(letters):
        if not isinstance(g, Glyph):
            raise ValueError("Expected original glyphs")
        if max(g.width, g.height) > 128:
            out[i] = _fallback(g)
        else:
            groups[g.width, g.height].append(i)
    for (w, h), positions in groups.items():
        step = min(1024, 1048576 // (w * h))
        for k in range(0, len(positions), step):
            indexes = positions[k : k + step]
            chunk = b"".join(letters[i].rgba for i in indexes)
            field = np.empty((len(indexes), h, w), "f")
            if len(chunk) != field.nbytes or not lib.code.prepare(
                chunk, len(indexes), w, h, field.ctypes.data
            ):
                raise ValueError("Inconsistent physical pixels")
            d = max(w, h)
            a, b = max(1, round(40 * w / d)), max(1, round(40 * h / d))
            target = np.empty((len(indexes), b, a), "f")
            method = cv2.INTER_AREA if d > 40 else cv2.INTER_LINEAR
            for source, dest in zip(field, target, strict=True):
                result = cv2.resize(source, (a, b), dst=dest, interpolation=method)
                if result is not dest:
                    dest[:] = result
            level = np.empty((len(indexes), 256), "u1")
            if not lib.code.pool(target.ctypes.data, len(indexes), a, b, level.ctypes.data):
                raise ArithmeticError("Error converting thumbnails")
            out[indexes] = level
    return out


def layout(index, q):
    n = len(index)
    pos = np.empty((n, 18), np.uint8)
    pos[:, 8:] = 0
    for dest, flag in ((pos[:q], 255), (pos[q:], 0)):
        r = len(dest)
        t = np.arange(r)
        dest[:, 0] = flag
        dest[:, 1] = 255 * (t == 0)
        dest[:, 2] = 255 * (t == r - 1)
        dest[:, 3] = np.rint(255 * t / max(r - 1, 1))
        dest[:, 4] = np.rint(255 / np.sqrt(t + 1))
        dest[:, 5] = np.rint(255 / np.sqrt(r - t))
        dest[:, 6] = round(255 * r / 1024)
        dest[:, 7] = 255 * (t % 192 == 0)
    table = index[:q, None] == index[None, q:]
    for i, run in enumerate((1, 2, 4, 8, 16)):
        if min(q, n - q) < run:
            break
        if i:
            step = run // 2
            table = table[:-step, :-step] & table[step:, step:]
        for field, present in ((pos[:q], table.any(1)), (pos[q:], table.any(0))):
            field[: len(present), 8 + 2 * i] = 255 * present
            field[run - 1 :, 9 + 2 * i] = 255 * present
    return pos.astype("f") / 255


class Observation(NamedTuple):
    pictures: np.ndarray
    index: np.ndarray
    query: int
    margins: np.ndarray


@dataclass(frozen=True)
class Selection:
    pictures: Folio
    coordinate: bytes
    start: int
    probability: float
    alternative: float | None

    @property
    def stop(self):
        return self.start + len(self.pictures)


def decode(scores, p):
    if scores.ndim != 2 or scores.shape != (len(p), BAND) or not 0 < len(p) < MAX:
        raise ValueError("Invalid band")
    at = int(scores.argmax())
    first = float(scores.flat[at])
    if not np.isfinite(first):
        raise ArithmeticError("Invalid answer")
    left, n = divmod(at, BAND)
    # Compute probabilities on all legal spans. Preserve the first-order tie rule.
    mass = np.exp(scores - first)
    total = float(mass.sum(dtype="d"))
    if not 1 <= total <= scores.size:
        raise ArithmeticError("Invalid partition")
    mass.flat[at] = 0.0
    other = float(mass.max()) / total
    packet = Edges(left, n + 1).pack()
    edge, errors = Edges.receive(packet)
    if any(errors) or edge.left != left or edge.length != n + 1:
        raise ArithmeticError("Changed output coordinate")
    picture = edge.subset(p).strip_labels()
    return Selection(picture, packet, left, 1 / total, other or None)


def key(g):
    return g.width, g.height, g.rgba


class Reader:
    def __init__(self, state, *, lib=None):
        self.library = native() if lib is None else lib
        self.weights = packed(state)
        if self.library.code.dimensions() != self.weights.size:
            raise ValueError("Weight layout mismatch")

    @classmethod
    def load(cls, pin, *, root=ROOT, file=None, lib=None):
        root = Path(root).resolve()
        card = root / FOLDER / "find-shift.json"
        if not pin or digest(card) != pin:
            raise ValueError("Require terminal fit")
        info = json.loads(card.read_bytes())
        weights = (root / (file or info["file"])).resolve()
        if not (
            info["arm"] == "shift"
            and info["stage"] == "find"
            and info["steps"] == info["total"] == 13575
            and info["parameters"] == PARAMETERS
            and weights.is_relative_to(root)
            and digest(weights) == info["weights"]
        ):
            raise ValueError("Wrong checkpoint")
        return cls(load_file(str(weights)), lib=lib)

    def page(self, p):
        if not isinstance(p, Folio) or not 0 < len(p) < MAX:
            raise ValueError("Invalid page")
        cells = {key(g): g for g in p.cells}
        fields = planes(self.library, list(cells.values()))
        fields.setflags(write=False)
        return MappingProxyType(dict(zip(cells, fields, strict=True)))

    def observe(self, q, p, memory=None):
        if (
            not isinstance(q, Folio)
            or not isinstance(p, Folio)
            or not len(q)
            or not len(p)
            or len(q) + len(p) > MAX
        ):
            raise ValueError("Expected a question and passage up to 960 cells together")
        bank = {}
        unique = []
        ids = []
        for g in (*q.cells, *p.cells):
            k = key(g)
            location = bank.get(k)
            if location is None:
                bank[k] = location = len(bank)
                unique.append(g)
            ids.append(location)
        if memory is None:
            values = planes(self.library, unique)
        else:
            values = np.empty((len(unique), 256), "u1")
            missing = []
            for k, j in bank.items():
                if k in memory:
                    values[j] = memory[k]
                else:
                    missing.append(j)
            if missing:
                values[missing] = planes(self.library, [unique[i] for i in missing])
        index = np.asarray(ids, np.int32)
        return Observation(LEVELS[values], index, len(q), layout(index, len(q)))

    def logits(self, states):
        pix, ids, q, extra = states
        n, k = ids.size, len(pix)
        if not (
            0 < k <= n <= MAX
            and isinstance(q, int)
            and not isinstance(q, bool)
            and 0 < q < n
            and pix.shape == (k, 256)
            and ids.shape == (n,)
            and extra.shape == (n, 18)
            and pix.dtype == extra.dtype == np.dtype("f")
            and ids.dtype == np.int32
            and all(i.flags.c_contiguous and i.flags.aligned for i in (pix, ids, extra, self.weights))
        ):
            raise ValueError("Unexpected shape or data type")
        result = np.empty((n - q, BAND), "f")
        w = self.weights
        if w.dtype != np.float32 or w.ndim != 1 or w.size != self.library.code.dimensions():
            raise ValueError("Invalid state")
        code = self.library.code.glance(
            w.ctypes.data,
            w.size,
            pix.ctypes.data,
            k,
            pix.nbytes,
            ids.ctypes.data,
            n,
            q,
            extra.ctypes.data,
            extra.size,
            result.ctypes.data,
            result.size,
        )
        if code != 1:
            raise ValueError(f"Failed visual reading ({code})")
        return result

    def select(self, q, p, memory=None):
        return decode(self.logits(self.observe(q, p, memory)), p)
