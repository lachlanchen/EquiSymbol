"""Local HUST-OBC projection. The predictor receives canvases, never paths or categories."""

from __future__ import annotations
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile
import cv2
import numpy as np
import orjson
from radial.glyph_sign import H, center, outline
from research.stream_legend import ROOT, EVIDENCE, sha, read

PREVIOUS = ROOT / "heritage"
LOCAL = PREVIOUS / "oracle"
PUBLIC = EVIDENCE / "heritage/oracle"
SOURCES = PUBLIC / "sources.json"
INVENTORY = PUBLIC.parent / "inventory.json"
DESIGN = PUBLIC / "sources.md"
NAMES = ("train", "val", "test", "unassigned")
OVERLAP = Path("research/stream_oracle_overlap.cpp")
PINS = {
    DESIGN: "188ad8ca0e59f77b8eb93da64c83e1e5114ef4f9414a9f89a8c7f358abb93e84",
    INVENTORY: "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2",
    PUBLIC.parent / "printed.json": "ecbab20eaa90fe0cb5c3eb0df18faf61c1279a4253d6e2ce5d19352ecc52b8a6",
    LOCAL / "HUST-OBC.zip": "0d00a4de8dd9ce7b7495d7b26f3c80098ee9975b91615211dde02e569bf0ad9d",
    LOCAL / "Validation_label.json": "406ad244008502401d6c0a690c7e0699896fbcb1b67cd09b36e5dc354158bd8f",
    LOCAL / "Validation_train.json": "dd155d04d924f5b14a2baaf181841cf4527ef542cd1aa7ba20747edc0e92b58f",
    LOCAL / "Validation_val.json": "6b25bc8112b2676d822f3088fd769869987bf73f6909d2577e27046e979d679b",
    LOCAL / "Validation_test.json": "633ce2b36e13ea62e5ee6ecf708e9a73ef835dd4d920baf3806048999cc1fb79",
}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def check(paths):
    for path, pin in paths.items():
        if sha(path) != pin:
            raise ValueError(f"Unexpected input {path}")


def members(z: ZipFile):
    """Python 3.10 decodes non-UTF8 ZIP filenames as CP437. Restore the original GBK."""
    entries = {}
    for f in z.infolist():
        if f.is_dir():
            continue
        name = f.filename if f.flag_bits & 0x800 else f.filename.encode("cp437").decode("gb18030")
        if name in entries or ".." in name.split("/") or not name.startswith("HUST-OBC/"):
            raise ValueError("Non-unique or invalid relative address")
        entries[name] = f
    return entries


def validate(entries):
    mapping = read(LOCAL / "Validation_label.json")
    groups = {i: tuple(k.split("_")) for k, i in mapping.items()}
    ids = {k: i for i, v in groups.items() for k in v}
    if len(groups) != 1588 or len(ids) != 1781 or sum(map(len, groups.values())) != len(ids):
        raise ValueError("missing publisher IDs")
    rosters = {}
    seen = set()
    for split in NAMES[:3]:
        rows = read(LOCAL / ("Validation_" + split + ".json"))
        out = []
        for r in rows:
            path = r["path"].removeprefix("../")
            parts = path.split("/")
            if (
                len(parts) not in (4, 5)
                or path in seen
                or path not in entries
                or parts[1] != "deciphered"
            ):
                raise ValueError(f"Unexpected publisher address {path}")
            if mapping[parts[2]] != r["label"] or ids[parts[-2]] != r["label"]:
                raise ValueError("publisher category mismatch")
            seen.add(path)
            out.append((path, r["label"]))
        rosters[split] = out
    return groups, rosters


def shape(raw):
    # Read only pixel samples, with transparency on paper. Never consult a name or the kind of sign.
    a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint8:
        raise ValueError("unsupported raster")
    if a.ndim == 3:
        gray = cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY)
        if a.shape[2] == 4:
            gray = 255 - (((255 - gray).astype(np.uint16) * a[:, :, 3] + 127) // 255).astype(np.uint8)
    else:
        gray = a
    edge = np.concatenate([gray[0], gray[-1], gray[1:-1, 0], gray[1:-1, -1]])
    dark = bool(np.median(edge) < 128)
    ink = gray if dark else 255 - gray
    item = center(ink.astype(np.float32) / 255.0)
    canvas = np.zeros((H, H), np.uint8) if item is None else item[0]
    return canvas, outline(canvas), dark, gray


def within(a, b):
    u = int.from_bytes(a, "little")
    v = int.from_bytes(b, "little")
    return bool(u and v) and 100 * (u ^ v).bit_count() <= 7 * (u.bit_count() + v.bit_count())


class Screen:
    def __init__(self):
        with tempfile.TemporaryDirectory() as directory:
            lib = Path(directory) / "screen.so"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-march=native",
                    "-fPIC",
                    "-shared",
                    str(OVERLAP),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            self.f = ctypes.CDLL(str(lib)).matches
        self.f.restype = ctypes.c_int
        self.f.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]

    def __call__(self, queries, bank):
        if not all(len(x) == 128 for arr in (queries, bank) for x in arr):
            raise ValueError("expected 32 by 32 binary shapes")
        if max(len(queries), len(bank)) >= 2**31:
            raise ValueError("excessive shape count")
        result = np.full(len(queries), -2, dtype=np.int32)
        if self.f(b"".join(queries), len(queries), b"".join(bank), len(bank), result.ctypes.data):
            raise ValueError("screen failed")
        if (result < -1).any() or (result >= len(bank)).any():
            raise ValueError("bad witness index")
        for j in np.flatnonzero(result >= 0):
            if not within(queries[j], bank[result[j]]):
                raise ValueError("bad witness")
        return result


def authorize(pin):
    if not pin or sha(SOURCES) != pin:
        raise ValueError("missing external source digest")
    manifest = read(SOURCES)
    check(manifest["inputs"])
    if manifest["code"][str(Path("research/stream_oracle_data.py"))] != sha(__file__):
        raise ValueError("loader has changed")
    return manifest


def rasters(split, pin):
    if split not in NAMES:
        raise ValueError(split)
    name = split + ".u8"
    handle = LOCAL / name
    meta = authorize(pin)
    check({handle: meta["files"][name]})
    return np.memmap(handle, np.uint8, mode="r", shape=(meta["counts"][split]["total"], H, H))


def records(split, pin):
    if split not in NAMES:
        raise ValueError(split)
    name = split + ".jsonl"
    handle = LOCAL / name
    meta = authorize(pin)
    check({handle: meta["files"][name]})
    with handle.open("rb") as f:
        for line in f:
            yield orjson.loads(line)
