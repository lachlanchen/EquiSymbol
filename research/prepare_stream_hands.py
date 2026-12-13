"""Take unlabelled held shapes out of the handwriting bank before any learning."""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from radial.stream_folio import Glyph
from radial.stream_reading_pixels import panel, coarse, glyph_views
from research import prepare_stream_editions as prepared, stream_heritage as old
from research.prepare_stream_reading_layer import FILES, DOC
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

HERE = prepared.OUT / "recognition"
LOCAL = prepared.LOCAL / "recognition"
FOLDER = LOCAL / "material"
RULE = "df80a83809d66558c38231496beb6c75fadd1497ea242cb44bd69916c989632c"
SELECTION = "da9bf0b51f2557ea292a766410b8b89a0c1e1efbc8811932072ee6b6a23c3d83"
RESERVATION = "6683df55b1eec772a4c8034e1718186e475133a86ead662bb80533867592d571"
PLAN = HERE / "design.md"
CARD = HERE / "sources.json"
ALPHABET = FILES / "alphabet.txt"
BASE = DOC.with_name("choice.json")
NAMES = ("EMNIST", "hanziyuan", "evobc", "obimd")
SCRIPT = "research/prepare_stream_hands.py"
RECORD = np.dtype(
    [("label", "<u2"), ("family", "u1"), ("index", "<u4"), ("physical", "V32"), ("sensor", "V32")]
)
BYTES = 48 * 48 + 16 * 16


def bindings():
    if not __debug__ or sha(PLAN) != RULE or sha(BASE) != SELECTION or sha(prepared.BOOK) != RESERVATION:
        raise ValueError("Use the prior reading and intervention releases")
    fixed = prepared.bindings()
    verify = read(old.TEMP)["files"]
    for k in old.PARTS:
        for ext in (".jsonl", ".bits"):
            fn = old.TARGET / (k + ext)
            assert sha(fn) == verify[fn.name]
            fixed[str(fn)] = verify[fn.name]
    assert sha(ALPHABET) == read(DOC)["files"]["alphabet.txt"]
    return fixed | {
        str(p): sha(p)
        for p in (
            SCRIPT,
            PLAN,
            BASE,
            prepared.BOOK,
            ALPHABET,
            DOC,
            "research/prepare_stream_editions.py",
            "radial/stream_typebank.py",
            "radial/stream_atlas.py",
        )
    }


def alphabet():
    names = ALPHABET.read_bytes().decode()
    if len(set(names)) != len(names) or len(names) != 34840:
        raise ValueError("Use the original address set")
    return names


def hands(fit, *, labels=False):
    """Keep letters apart from their images until the split permits them."""
    tag = "train" if fit else "test"
    n = 697932 if fit else 116323
    with ZipFile(prepared.EMNIST) as data:
        prefix = "gzip/emnist-byclass-"
        if labels:
            codes = {
                int(i): chr(int(j))
                for i, j in (s.split() for s in data.read(prefix + "mapping.txt").splitlines())
            }
            truth = gzip.decompress(data.read(prefix + tag + "-labels-idx1-ubyte.gz"))
            assert (
                len(codes) == 62 and struct.unpack(">II", truth[:8]) == (2049, n) and len(truth) == n + 8
            )
        with data.open(prefix + tag + "-images-idx3-ubyte.gz") as raw, gzip.GzipFile(
            fileobj=raw, mode="rb"
        ) as src:
            assert struct.unpack(">4I", src.read(16)) == (2051, n, 28, 28)
            for i in range(0, n, 1024):
                count = min(1024, n - i)
                cells = np.frombuffer(src.read(count * 784), "u1").reshape(count, 28, 28)
                for j, tile in enumerate(cells):
                    v = codes[truth[i + j + 8]] if labels else None
                    yield "EMNIST", i + j, v, 255 - tile.T
            assert not src.read(1)


def ancient(split, *, labels=False):
    with (old.TARGET / (split + ".bits")).open("rb") as f:
        for i, r in enumerate(old.roster(split)):
            data = np.array(old.original(f, r))
            assert data.dtype == np.uint8 and data.shape in ((32, 32), (64, 64))
            yield r["source"], i, r["c"] if labels else None, data


def planes(gray):
    a, b = panel(gray)
    return coarse(a[None]).tobytes() + b.tobytes()


def signature(gray, check=False):
    raster = sha256(struct.pack(">II", *gray.shape) + gray.tobytes()).digest()
    views = planes(gray)
    assert len(views) == BYTES
    if check:
        a, b = glyph_views(Glyph.from_image(Image.fromarray(gray)))
        assert coarse(a[None]).tobytes() + b.tobytes() == views
    return raster, sha256(views).digest(), views


def denied():
    raw = set()
    views = set()
    seen = Counter()
    for k, rows in [("EMNIST", hands(False)), ("dev", ancient("dev")), ("test", ancient("test"))]:
        for source, i, blank, gray in rows:
            assert blank is None
            r, v, _ = signature(gray, i % 2048 == 0)
            raw.add(r)
            views.add(v)
            seen[k] += 1
        print("excluded", k, seen[k], flush=True)
    return raw, views, dict(seen)


def verified(pin):
    if not pin or sha(CARD) != pin:
        raise ValueError("Authenticated handwriting roster required")
    info = read(CARD)
    assert info["bindings"] == bindings() and info["files"] == {f.name: sha(f) for f in FOLDER.iterdir()}
    assert not info["cost"]["swap_bytes"]
    return info


def build(folder):
    raw, cameras, removed = denied()
    labels = {c: j for j, c in enumerate(alphabet())}
    counted = defaultdict(Counter)
    entries = {}
    units = {}
    shape_ambiguous = set()
    camera_ambiguous = set()
    used = Counter()
    valid = 0
    with (folder / "rows.bin").open("wb") as meta, (folder / "planes.bin").open("wb") as pics:
        for rows in (hands(True, labels=True), ancient("fit", labels=True)):
            for source, i, c, gray in rows:
                stats = counted[source]
                stats["all"] += 1
                if i % 100000 == 0:
                    print("source", source, i, "retained", valid, flush=True)
                if c not in labels:
                    stats["unsupported"] += 1
                    continue
                label = labels[c]
                r, v, views = signature(gray, i % 2048 == 0)
                if r in raw:
                    stats["held_raster"] += 1
                    continue
                if v in cameras:
                    stats["held_sensor"] += 1
                    continue
                if r in entries:
                    key = entries[r]
                    if isinstance(key, int):
                        if key == label:
                            stats["repeated"] += 1
                            continue
                        entries[r] = {key, label}
                        shape_ambiguous.add(r)
                    elif label in key:
                        stats["repeated"] += 1
                        continue
                    else:
                        key.add(label)
                else:
                    entries[r] = label
                if units.setdefault(v, label) != label:
                    camera_ambiguous.add(v)
                meta.write(struct.pack("<HBI", label, NAMES.index(source), i) + r + v)
                pics.write(views)
                valid += 1
                used[label] += 1
                stats["retained"] += 1
    assert set(counted) == set(NAMES) and valid and sum(used.values()) == valid
    assert (folder / "planes.bin").stat().st_size == BYTES * valid
    records = np.fromfile(folder / "rows.bin", dtype=RECORD)
    assert len(records) == valid and Counter(map(int, records["label"])) == used
    assert not (raw & entries.keys()) and not (cameras & units.keys())
    return dict(
        counts=dict(counted),
        excluded=removed,
        records=valid,
        types=len(used),
        physical=len(entries),
        physical_ambiguous=len(shape_ambiguous),
        camera=len(units),
        camera_ambiguous=len(camera_ambiguous),
    )


def main(rule):
    t = perf_counter()
    root = cpu()
    cv2.setNumThreads(1)
    if rule != RULE or FOLDER.exists() or CARD.exists():
        raise ValueError("First material pass only")
    fixed = bindings()
    alphabet()
    LOCAL.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=LOCAL) as tmp:
        source = Path(tmp)
        info = build(source)
        assets = {p.name: sha(p) for p in sorted(source.iterdir())}
        assert fixed == bindings()
        source.rename(FOLDER)
    write(CARD, dict(bindings=fixed, files=assets, **info, cost=receipt(root, t)))
    print("terminal", sha(CARD), info, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
