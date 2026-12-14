"""Replay HUST-OBC from original bytes, and re-evaluate the screen with intersection bounds."""

from __future__ import annotations

from collections import Counter, defaultdict
import ctypes
from pathlib import Path
import subprocess
import tempfile
import time
from zipfile import ZipFile
import cv2
import numpy as np
import orjson
from research.stream_legend import sha, read, write
from research.stream_oracle_data import PREVIOUS, LOCAL, PUBLIC, SOURCES, digest

PIN = "affed90cc91fd6e28abc0a828eab8b94bb53123888383e5ef8eea7ae9ebf6bb3"
CODE = Path("research/stream_oracle_recount.cpp")
REPORT = PUBLIC / "source-check.json"


def smaller(tile):
    # Area pooling by 3/2. Every edge in source coordinates is an integer or a half.
    v = tile.astype(np.uint16).reshape(-1, 16, 3, 16, 3)
    x = v[:, :, :, :, 1:2] + 2 * v[:, :, :, :, ::2]
    z = x[:, :, 1:2] + 2 * x[:, :, ::2]
    # Odd denominator 9, so no half-integer ties.
    return np.packbits((z >= 986).reshape(len(v), 1024), axis=-1)


def process(raw):
    p = cv2.imdecode(np.frombuffer(raw, dtype="u1"), -1)
    if p.ndim == 3:
        g = cv2.cvtColor(p, cv2.COLOR_BGRA2GRAY)
        a = p[:, :, 3].astype(np.uint32) if p.shape[-1] == 4 else 255
        p = ((g.astype(np.uint32) * a + (255 - a) * 255 + 127) // 255).astype(np.uint8)
    boundary = np.r_[p[0], p[-1], p[1:-1, 0], p[1:-1, -1]]
    # All released observations here have light paper.
    assert np.median(boundary) >= 128
    ink = 255 - p
    y, x = np.where(ink >= 97)
    canvas = np.zeros((48, 48), np.uint8)
    if len(x):
        view = ink[min(y) : max(y) + 1, min(x) : max(x) + 1]
        k = 42 / max(view.shape)
        h, w = [max(1, round(k * extent)) for extent in view.shape]
        v = cv2.resize(view.astype(np.float32) / 255, (w, h), interpolation=1 if k >= 1 else 3)
        i, j = (48 - h) // 2, (48 - w) // 2
        canvas[i : i + h, j : j + w] = np.round(v * 255).clip(0, 255).astype(np.uint8)
    return canvas, p.shape


class Comparison:
    def __init__(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "audit.so"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-march=native",
                    "-fPIC",
                    "-shared",
                    str(CODE),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            self.compare = ctypes.CDLL(str(lib)).recount
        self.compare.restype = ctypes.c_int
        self.compare.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]

    def __call__(self, queries, table):
        a = b"".join(queries)
        b = b"".join(table)
        if (len(a), len(b)) != (128 * len(queries), 128 * len(table)):
            raise ValueError("shape size")
        out = np.zeros(len(queries), np.uint8)
        status = self.compare(a, len(queries), b, len(table), out.ctypes.data)
        if status != 0:
            raise ValueError("native audit failed")
        return out


def previous():
    bank = set()
    for part in ["fit", "dev", "test"]:
        raw = (PREVIOUS / (part + ".code")).read_bytes()
        bank.update(raw[i : i + 128] for i in range(0, len(raw), 128))
        if part != "fit":
            for r in read(PREVIOUS / (part + "-type.json")):
                image = (PREVIOUS / (part + "-type") / (r["png"] + ".png")).read_bytes()
                assert digest(image) == r["png"]
                bank.add(smaller(process(image)[0]).tobytes())
    with np.load(PREVIOUS / "printed.npz") as f:
        atlas = f["ink"]
        for start in range(0, len(atlas), 1024):
            bank.update(k.tobytes() for k in smaller(atlas[start : start + 1024]))
    bank.discard(bytes(128))
    return bank


def main():
    if not __debug__:
        raise ValueError("verification needs assertions")
    if REPORT.exists():
        raise FileExistsError(REPORT)
    started = time.perf_counter()
    cv2.setNumThreads(1)
    assert sha(SOURCES) == PIN
    m = read(SOURCES)
    for k, v in {**m["inputs"], **m["code"], **{LOCAL / k: v for k, v in m["files"].items()}}.items():
        assert sha(k) == v, k
    tables = {"prior": previous()}
    assert len(tables["prior"]) == m["prior"]["unique"]
    print("previous checked", len(tables["prior"]), flush=True)
    test = Comparison()
    counts = Counter()
    with (PREVIOUS / "fit.jsonl").open("rb") as src:
        for r in src:
            counts[orjson.loads(r)["c"]] += 1
    results = {}
    earlier = set()
    enroll = Counter()
    with ZipFile(LOCAL / "HUST-OBC.zip") as book:
        addresses = {}
        for entry in book.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            if entry.flag_bits & 2048 == 0:
                name = name.encode("cp437").decode("gbk")
            assert name not in addresses
            addresses[name] = entry
        names = orjson.loads(book.read("HUST-OBC/deciphered/ID_to_chinese.json"))
        group = read(LOCAL / "Validation_label.json")
        literals = {v: names[k] if k in names and len(names[k]) == 1 else None for k, v in group.items()}
        for part in ["train", "val", "test", "unassigned"]:
            unassigned = part == "unassigned"
            with (LOCAL / (part + ".jsonl")).open("rb") as f:
                rows = [orjson.loads(t) for t in f]
            rasters = np.memmap(LOCAL / (part + ".u8"), np.uint8, "r").reshape(-1, 48, 48)
            codes = [s.tobytes() for s in smaller(rasters)]
            if unassigned:
                items = []
                cold = set().union(*tables.values())
                for n in sorted(
                    (k for k in addresses if k.startswith("HUST-OBC/undeciphered/")),
                    key=lambda k: digest(k.encode()),
                ):
                    if n.lower().split(".")[-1] not in ("png", "jpg", "jpeg", "bmp", "tiff", "tif"):
                        continue
                    v = smaller(process(book.read(addresses[n]))[0]).tobytes()
                    if v == bytes(128) or v in cold:
                        continue
                    items.append(dict(path="../" + n, label=None))
                    cold.add(v)
                    if len(items) == 1024:
                        break
            else:
                items = read(LOCAL / ("Validation_" + part + ".json"))
            assert len(items) == len(rows) == len(codes)
            first = {}
            assigned = defaultdict(set)
            for i, (v, r) in enumerate(zip(codes, items)):
                first.setdefault(v, i)
                assigned[v].add(r["label"])
            fresh = Counter()
            for i, (r, o, c) in enumerate(zip(rows, items, codes)):
                n = o["path"][3:]
                label = o["label"]
                if not unassigned:
                    assert group[n.split("/")[2]] == label
                assert (n, label, i, n.split("/")[-1][0]) == (
                    r["path"],
                    r["category"],
                    r["index"],
                    r["source"],
                )
                assert (r["sha256"] in earlier) == r["earlier_bytes"]
                blob = book.read(addresses[n])
                assert digest(blob) == r["sha256"] and digest(c) == r["outline"]
                v, dims = process(blob)
                assert (
                    dims == (r["height"], r["width"])
                    and digest(v) == r["normalized"]
                    and np.array_equal(v, rasters[i])
                )
                assert r["literal"] == literals.get(label) and r["training"] == counts[r["literal"]]
                reason = (
                    "empty"
                    if c == bytes(128)
                    else "conflict"
                    if len(assigned[c]) > 1
                    else "first"
                    if first[c] == i
                    else "repeat"
                )
                assert r["within"] == reason and r["eligible"] == (reason == "first" and not r["cross"])
                if part == "train" and r["eligible"]:
                    enroll[label] += 1
                    assert r["anchor_rank"] == enroll[label]
                else:
                    assert r["anchor_rank"] is None
                if r["eligible"]:
                    fresh["clean"] += 1
                    if r["training"]:
                        fresh["named"] += 1
            earlier.update(r["sha256"] for r in rows)
            assert all(r["enrolled"] == (r["category"] in enroll) for r in rows)
            if not unassigned:
                for label, table in tables.items():
                    out = test(codes, table)
                    for i, (v, hit) in enumerate(zip(codes, out)):
                        value = "identical" if v in table else "near" if hit else None
                        assert rows[i]["cross"].get(label) == value
                        if value:
                            fresh[label + "_" + value] += 1
                    assert all(set(r["cross"]) <= set(tables) for r in rows)
            original = m["counts"][part]["clean"]
            assert (fresh["clean"], fresh["named"]) == (original["rows"], original["known"]["rows"])
            results[part] = dict(checked=len(rows), recount=fresh)
            tables[part] = set(codes)
            tables[part].discard(bytes(128))
            print(part, len(rows), fresh, "time", time.perf_counter() - started, flush=True)
    write(
        REPORT,
        dict(
            sources=PIN,
            code={str(p): sha(p) for p in (CODE, Path("research/check_stream_oracle_data.py"))},
            partitions=results,
            elapsed=time.perf_counter() - started,
        ),
    )
    print(sha(REPORT))


if __name__ == "__main__":
    main()
