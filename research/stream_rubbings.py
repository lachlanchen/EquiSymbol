"""Rebuild the full-rubbing input split. Keep its training and evaluation views separate."""

from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import io
import re
import time
from zipfile import ZipFile

import numpy as np
import orjson
from PIL import Image

from research.stream_bone_pairs import (
    PROJECT,
    LOCAL as OLD,
    PUBLIC as LOG,
    SPLITS,
    hash64,
    panel,
    verify,
)
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt

ROOT = OLD / "whole"
PUBLIC = LOG / "whole"
PLAN = "7f77287260933eb3b336355f8ddb995d9c64a2ae7621b82725896a0abc709cd3"
PANELS = "46ce774841983c8c5cccc1395a425eda5dc16968aff87d2c8c84a45d011a9752"
RUBBING = PROJECT / "artifacts/oracle_rubbing_source/rubbing.zip"
INDEX = PROJECT / "artifacts/oracle_semantic_sources/data.json"
ARCHIVE = "4d07dca94e94c2d17edd7fa25be72b5673161c0c2d03dac4d2c094e5341b7747"
CATALOG = "b504b0d4e7a0126d494c161f5445c5ee4225659ff5e94182685fce35d261aa19"
SOURCE = PUBLIC / "sources.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def rectangle(image, x):
    a, b, w, h = [int(float(v)) for v in x.split(",")]
    if min(a, b) < 0 or min(w, h) <= 1 or a + w > image.width or b + h > image.height:
        raise ValueError("Invalid rectangle")
    return (a, b, a + w, b + h)


def square(patch):
    w, h = patch.size
    gray = patch if patch.mode == "L" else patch.convert("L")
    x = np.asarray(gray)
    bg = int(np.median(np.concatenate((x[0], x[-1], x[:, 0], x[:, -1]))))
    a, b = [max(1, round(64 * k / max(w, h))) for k in (w, h)]
    out = np.full((64, 64), bg, dtype="uint8")
    u, v = (64 - a) // 2, (64 - b) // 2
    out[v : v + b, u : u + a] = np.asarray(gray.resize((a, b), Image.Resampling.BILINEAR))
    return out


def load_image(raw):
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("L")


def ledger(part, kind):
    if part not in SPLITS or kind not in ("input", "reference"):
        raise ValueError("No such roster")
    return ROOT / f"{part}.{kind}.jsonl.gz"


def bindings():
    if sha(PUBLIC / "plan.md") != PLAN or sha(RUBBING) != ARCHIVE:
        raise ValueError("Changed book")
    return dict(plan=PLAN, catalog=CATALOG, archive=ARCHIVE, panels=PANELS, api=sha(__file__))


def source(pin):
    info = verify(SOURCE, pin)
    if info["bind"] != bindings():
        raise ValueError("New source code or input")
    return info


def rows(info, part, kind="input"):
    p = ledger(part, kind)
    if sha(p) != info["parts"][part][kind]:
        raise ValueError("Different roster")
    with gzip.open(p, "rb") as stream:
        return [orjson.loads(r) for r in stream]


def images(info, part):
    with ZipFile(RUBBING) as f:
        for r in rows(info, part):
            payload = f.read(r["member"])
            if digest(payload) != r["raw"]:
                raise ValueError("Different original")
            im = load_image(payload)
            if list(im.size) != r["size"] or digest(im.tobytes()) != r["pixels"]:
                raise ValueError("Changed rendering")
            yield r, im


def examples(info, part):
    if part not in ("train", "dev"):
        raise ValueError("Fitting cannot open evaluation sites")
    for (r, im), t in zip(images(info, part), rows(info, part, "reference"), strict=True):
        if r["piece"] != t["piece"]:
            raise ValueError("Unmatched image")
        yield r, im, t


def from_piece(piece, addresses, catalog, archive):
    rec = catalog[piece]
    filename = rec["Rubbing"]
    raw = archive.read(filename)
    im = load_image(raw)
    sites = []
    for pos in addresses:
        g = rec["RecordUtilSentenceGroupVoList"][pos.group]
        if not re.fullmatch(r"InscriptionSentence\d*", g["GroupCategory"]):
            raise ValueError("Different field")
        group = sorted(g["RecordUtilOracleCharVoList"], key=lambda c: c.get("OrderNumber", 0))
        rect = rectangle(im, group[pos.position]["Position"])
        if hash64(square(im.crop(rect))) != pos.rubbing:
            raise ValueError("Rubbing changed")
        sites.append(dict(box=rect, address=pos.index, group=pos.group, position=pos.position))
    return (
        dict(piece=piece, member=filename, raw=digest(raw), pixels=digest(im.tobytes()), size=im.size),
        dict(piece=piece, sites=sites),
    )


def overlaps(parts):
    keys = {k: set((p["pixels"], *p["size"]) for p, _ in group) for k, group in parts.items()}
    return {
        k: [
            p["piece"]
            for p, _ in group
            if any((p["pixels"], *p["size"]) in values for other, values in keys.items() if k != other)
        ]
        for k, group in parts.items()
    }


def save(p, seq):
    p.write_bytes(
        gzip.compress(b"".join(orjson.dumps(x) + b"\n" for x in seq), compresslevel=4, mtime=0)
    )
    return sha(p)


def prepare():
    begin = time.perf_counter()
    cgroup = cpu()
    if SOURCE.exists() or sha(INDEX) != CATALOG:
        raise ValueError("Wrong data or duplicate")
    bind = bindings()
    ROOT.mkdir(parents=True, exist_ok=True)
    catalog = {d["RubbingName"]: d for d in orjson.loads(INDEX.read_bytes())}
    parts = {}
    with ZipFile(RUBBING) as archive:
        for part in SPLITS:
            table = defaultdict(list)
            for p in panel(PANELS, part):
                table[p.piece].append(p)
            parts[part] = [from_piece(piece, a, catalog, archive) for piece, a in table.items()]
            print("verified", part, len(table), flush=True)
    excluded = overlaps(parts)["train"]
    parts["train"] = [p for p in parts["train"] if p[0]["piece"] not in excluded]
    if len(parts["train"]) < 8000:
        raise ValueError("Whole-image overlaps too large")
    remaining = overlaps(parts)
    report = {}
    for part, group in parts.items():
        n = [len(x["sites"]) for _, x in group]
        report[part] = dict(
            input=save(ledger(part, "input"), [x for x, _ in group]),
            reference=save(ledger(part, "reference"), [x for _, x in group]),
            count=len(group),
            sites=sum(n),
            maximum=max(n),
            three=sum(k >= 3 for k in n),
            shared=len(remaining[part]),
            distinct=len({(r["pixels"], *r["size"]) for r, _ in group}),
        )
    assert report["train"]["shared"] == 0
    write(
        SOURCE,
        dict(bind=bind, parts=report, excluded_train=len(excluded), resources=receipt(cgroup, begin)),
    )
    print(sha(SOURCE), report)


if __name__ == "__main__":
    prepare()
