"""Validate the public HCSU edition. Join by archive identity, not by list order.

Evaluation only. The application never receives filenames or metadata.
"""

from __future__ import annotations
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import re
import sys
import time
import resource
import cv2
import numpy as np
from PIL import Image

from radial.glyph_sign import center, outline
from radial.glyph_pixels import ink_field
from radial.stream_atlas import normalize
from research.stream_calligraphy_sources import ROOT, FOLDER, ensure
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.stream_cursive_sources import MANIFEST, BOOK
from research.stream_heritage import TARGET, TEMP

DIR = Path(".local/stream-v1/handwriting/transfer")
LOCAL = DIR / "records.jsonl.gz"
PREP = FOLDER / "preparation.json"
NCCU = "f9835fca6154738d5a6d3af2f1947d70dbf74b98b0f35a540050b112a3dd7a6d"
HISTORICAL = "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2"
SOURCES = ("bei", "tie")


def access(corpus):
    if corpus not in SOURCES:
        raise KeyError("Unknown publication")
    import pyzipper

    # The archive access values are published in the original README. They
    # never enter a child process, command line, error string or export.
    parts = re.findall(
        r"\x60" + corpus + r"\.zip\x60:\s*\x60([^\x60]+)\x60", (ROOT / "README.md").read_text()
    )
    if len(parts) != 1:
        raise ValueError("Expected one publisher instruction")
    a = pyzipper.AESZipFile(ROOT / (corpus + ".zip"), "r")
    a.setpassword(parts[0].encode())
    return a


def member(f):
    if f.is_dir():
        return None
    if f.file_size > 4 * 1024**2 or f.file_size <= 0:
        raise ValueError("Unexpected image size")
    name = f.filename if f.flag_bits & 2048 else f.filename.encode("cp437").decode("gb18030")
    parts = name.split("/")
    if len(parts) != 2 or any(x in ("", ".", "..") for x in parts):
        raise ValueError("Expected one folder")
    return tuple(parts)


def addresses(data, entries):
    index = {}
    for i, a in enumerate(data):
        k = (a["calligrapher"], a["filename"])
        if k in index or not k[0] or not k[1]:
            raise ValueError("Ambiguous address")
        index[k] = i
    fonts = {k[0] for k in index}
    order = []
    for j, m in enumerate(entries):
        if m is None:
            continue
        d, f = m
        candidates = [author for author in fonts if author in d]
        if len(candidates) != 1:
            raise ValueError("Ambiguous hand")
        chosen = (candidates[0], f)
        if chosen not in index:
            raise ValueError("Unexpected file")
        order.append((j, index.pop(chosen)))
    if index:
        raise ValueError("Incomplete archive")
    return order


def read_one(z, f):
    if not member(f):
        raise ValueError("Not an image")
    raw = z.read(f)
    if len(raw) != f.file_size:
        raise ValueError("Image width")
    with Image.open(BytesIO(raw)) as im:
        if not (2 <= min(im.size) and max(im.size) <= 2048):
            raise ValueError("Image size")
        return raw, im.copy()


def record(corpus, z, j, i, a):
    raw, im = read_one(z, z.infolist()[j])
    mark = center(ink_field(im))
    code = outline(mark[0]).hex() if mark is not None else None
    fg = normalize(np.asarray(im.convert("L")))
    c = a["char"]
    return dict(
        corpus=corpus,
        order=j,
        metadata=i,
        sha=sha256(raw).hexdigest(),
        size=im.size,
        rgba=sha256(im.convert("RGBA").tobytes()).hexdigest(),
        shape=code,
        mask=sha256(fg.tobytes()).hexdigest(),
        hand=a["calligrapher"],
        kind=a["script_type"],
        grade=a["quality"],
        c=c,
        single=len(c) == 1 and c.isalpha() and c not in ("□", "�"),
    )


def image_rows(pin):
    if sha(PREP) != pin:
        raise ValueError("Unverified edition")
    d = read(PREP)
    ensure(d["source"])
    rows = list(load_rows(LOCAL, d["ledger"]))
    for name in SOURCES:
        with access(name) as z:
            for r in rows:
                if r["corpus"] != name:
                    continue
                raw, im = read_one(z, z.infolist()[r["order"]])
                if (
                    sha256(raw).hexdigest() != r["sha"]
                    or sha256(im.convert("RGBA").tobytes()).hexdigest() != r["rgba"]
                ):
                    raise ValueError("Original changed")
                yield r, im


def main(source):
    import pyzipper

    start = time.perf_counter()
    cv2.setNumThreads(1)
    if PREP.exists() or LOCAL.exists():
        raise FileExistsError(PREP)
    ensure(source)
    if (
        sha(TEMP) != HISTORICAL
        or sha(MANIFEST) != NCCU
        or sha(TARGET / "fit.code") != read(TEMP)["files"]["fit.code"]
    ):
        raise ValueError("Unrecognized training material")
    seen = [
        r
        for r in load_rows(BOOK, read(MANIFEST)["ledger"])
        if r["split"] == "Training" and r["decision"] == "eligible"
    ]
    raw = {r["sha"] for r in seen}
    masks = {r["mask"] for r in seen}
    with (TARGET / "fit.code").open("rb") as f:
        historical = {v.hex() for v in iter(lambda: f.read(128), b"")}
    rows = []
    inventory = {}
    counts = defaultdict(set)
    for corpus in SOURCES:
        data = json.loads((ROOT / (corpus + "_annotations.json")).read_bytes())
        with access(corpus) as z:
            entries = z.infolist()
            if sum(y.file_size for y in entries) > 256 * 1024**2 or len(entries) > 10_000:
                raise ValueError("Bad zip size")
            linked = addresses(data, [member(f) for f in entries])
            local = []
            for j, i in linked:
                r = record(corpus, z, j, i, data[i])
                counts[r["shape"]].add(r["c"])
                local.append(r)
                if len(local) % 500 == 0:
                    print(corpus, len(local), round(time.perf_counter() - start, 1))
            rows.extend(local)
            inventory[corpus] = dict(
                rows=len(local),
                labels=len({r["c"] for r in local}),
                hands=len({r["hand"] for r in local}),
                scripts=Counter(r["kind"] for r in local),
                by_quality=Counter(str(r["grade"]) for r in local),
                order_match=sum(r["metadata"] == k for k, r in enumerate(local)),
                distinct_names=len({r["filename"] for r in data}),
                work_id=any(k in data[0] for k in ["work", "work_id", "volume", "page"]),
            )
    used = set()
    examples = []
    sampled = Counter()
    for i, a in enumerate(rows):
        flags = dict(
            malformed=not a["single"],
            missing=a["grade"] == "missing",
            blank=not a["shape"],
            matched=bool(a["shape"] in historical),
            nccu_source=a["sha"] in raw,
            nccu_mask=a["mask"] in masks,
            conflict=len(counts[a["shape"]]) > 1,
            repeated=a["shape"] in used,
        )
        if not any(flags.values()):
            used.add(a["shape"])
        a.update(flags=flags, clean=not any(flags.values()))
        g = a["corpus"], a["kind"]
        if sampled[g] < 2:
            examples.append(i)
        sampled[g] += 1
    log = save_rows(LOCAL, rows)
    for corpus in SOURCES:
        local = [r for r in rows if r["corpus"] == corpus]
        inventory[corpus].update(
            eligible=sum(r["clean"] for r in local),
            excluded=Counter(k for r in local for k, v in r["flags"].items() if v),
            distinct_rasters=len({r["rgba"] for r in local}),
            dimensions=Counter(str(r["size"]) for r in local),
        )
    write(
        PREP,
        dict(
            source=source,
            release=inventory,
            rows=len(rows),
            bytes_distinct=len({r["sha"] for r in rows}),
            marks_distinct=len(counts),
            unambiguous=len(used),
            shown=len(examples),
            ledger=log,
            selected=sha256(json.dumps(examples).encode()).hexdigest(),
            code=sha(__file__),
            historical=HISTORICAL,
            nccu=NCCU,
            checks=dict(nccu=len(seen), historic=len(historical)),
            helper=pyzipper.__version__,
            cpu_seconds=time.process_time(),
            elapsed=time.perf_counter() - start,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print("verified", sha(PREP))


if __name__ == "__main__":
    main(*sys.argv[1:])
