"""Index the owner's local dictionaries for interactive reading only.

No learned state, held panels or user questions are opened by this builder.
"""

from __future__ import annotations
from collections import defaultdict, Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import sqlite3
import zlib

import numpy as np

from radial.stream_shelf import Page, Shelf, normalized, file_hash
from equisymbol.visual_dialogue import characters as ch, volume as v
from research.vision_paths import ilm_root

BOOKS = {
    "unihan": ("Unihan", "Unicode v3"),
    "makemeahanzi": ("Make Me a Hanzi", "LGPL-3.0-or-later"),
    "wiktionary_glyph_origin": ("Wiktionary", "CC BY-SA 4.0"),
    "shuowen": ("說文解字", "Apache-2.0 (public domain text)"),
    "shuowen_duan_notes": ("說文解字注", "Apache-2.0 (public domain text)"),
}
PROTOCOL = Path("evidence/stream-v1/visual-library/local.md")


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(record):
    return json.dumps(
        record, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def verified():
    project = ilm_root()
    folder = project / "datasets/ilm_etym"
    old = project / "artifacts/historical_glyph_splits_v1"
    archive = project / "artifacts/cache/v34_historic_glyph_rasters_32.pt"
    manifest = json.loads((folder / "MANIFEST.json").read_bytes())
    pins = {
        "ILM-Etym": file_hash(folder / "MANIFEST.json"),
        "Hanziyuan training inventory": file_hash(old / "train.json"),
        "training cache": file_hash(archive),
    }
    require(
        pins["training cache"]
        == json.loads((old / "report.json").read_bytes())["raster_cache"][
            "cache_sha256"
        ],
        "Different historical cache",
    )
    for name in [
        *("zh/" + k + ".jsonl.gz" for k in BOOKS),
        *("glyphs/evobc_" + k + ".parquet" for k in v.STAGES),
    ]:
        pins[name] = file_hash(folder / name)
        require(pins[name] == manifest["files"][name]["sha256"], "Wrong source " + name)
    return folder, old, archive, pins


def entries(name, row):
    def join(v, sep=", "):
        if isinstance(v, str):
            return v
        return sep.join(dict.fromkeys(x for x in v or () if isinstance(x, str) and x))

    if name == "unihan":
        readings = row.get("readings") or {}
        yield (
            {},
            {
                "definition": row.get("definition_en"),
                "Mandarin": join(readings.get("mandarin")),
                "Cantonese": join(readings.get("cantonese")),
                "radical": (row.get("radical") or {}).get("char"),
                "strokes": str(row.get("strokes") or ""),
            },
        )
    elif name == "makemeahanzi":
        yield (
            {},
            {
                "definition": row.get("definition_en"),
                "Mandarin": join(row.get("pinyin")),
                **{
                    k: row.get(k)
                    for k in ("formation", "hint", "radical", "decomposition")
                },
            },
        )
    elif name == "wiktionary_glyph_origin":
        labels = {"glyph origin": join(row.get("texts"), " / ")}
        for analysis in row.get("analyses") or ():
            values = {
                "formation": analysis.get("formation"),
                "構形": analysis.get("formation_zh"),
                "components": join(
                    [
                        p.get("char")
                        for p in analysis.get("components") or ()
                        if isinstance(p, dict)
                    ],
                    " + ",
                ),
            }
            for key, val in values.items():
                if val:
                    labels.setdefault(key, val)
        for key, val in (row.get("readings") or {}).items():
            labels[key.replace("_", " ")] = join(val)
        yield {}, labels
    elif name == "shuowen":
        yield (
            {"entry": row["id"]},
            {
                "說文": row["text"],
                "部首": row.get("radical"),
                "反切": row.get("fanqie"),
                "聲符": join(row.get("phonetic")),
            },
        )
    elif name == "shuowen_duan_notes":
        for i, note in enumerate(row["notes"]):
            yield (
                {"entry": row["id"], "note": i},
                {"經文": note.get("text"), "段注": note.get("note")},
            )
    else:
        raise ValueError(name)


def eligible(head):
    return (
        isinstance(head, str)
        and head.isprintable()
        and v.han(head)
        and normalized(head) == head
    )


def notes(folder, stats):
    import gzip

    out = defaultdict(list)
    for name, (title, license) in BOOKS.items():
        rel = f"zh/{name}.jsonl.gz"
        with gzip.open(folder / rel, "rb") as stream:
            for i, line in enumerate(stream, 1):
                r = json.loads(line)
                if not eligible(r["char"]):
                    stats["skipped headings"] += 1
                    continue
                for loc, fields in entries(name, r):
                    valid = {
                        k: " ".join(val.split())
                        for k, val in fields.items()
                        if isinstance(val, str) and val.strip()
                    }
                    if not valid:
                        continue
                    addr = dict(
                        source=rel,
                        title=title,
                        head=r["char"],
                        id=i,
                        location=dict(line=i, terms=license, **loc),
                        facts=valid,
                        abridged=[],
                    )
                    out[r["char"]].append(addr)
                    stats[f"sections {name}"] += 1
    return out


def historical(folder, old, archive):
    import pyarrow.parquet as pq

    for stage in v.STAGES:
        name = f"glyphs/evobc_{stage}.parquet"
        for batch in pq.ParquetFile(folder / name).iter_batches(
            batch_size=1024, use_threads=False
        ):
            for r in batch.to_pylist():
                require(
                    r["stage"] == stage and len(r["bits"]) == 512, "Wrong script table"
                )
                yield (
                    r["char"],
                    stage,
                    name,
                    dict(
                        glyph=r["glyph_id"], source=r["source"], terms="CC BY-NC-SA 4.0"
                    ),
                    r["bits"],
                )
    import torch

    rasters = torch.load(archive, weights_only=True, map_location="cpu")["pixels"]
    for row in json.loads((old / "train.json").read_bytes()):
        for item in row["glyphs"]:
            if item["stage"] not in v.STAGES:
                continue
            i = item["raster_index"]
            bits = np.packbits(rasters[i].numpy().reshape(-1)).tobytes()
            require(
                len(bits) == 128 and digest(bits) == item["raster_sha256"],
                "Wrong training picture",
            )
            yield (
                row["char"],
                item["stage"],
                "Hanziyuan",
                dict(
                    entry=row["entry_id"],
                    label=item["label"],
                    index=i,
                    sha=item["sha256"],
                    terms="local reference",
                ),
                bytes(t ^ 255 for t in bits),
            )


def medoid(items):
    """Maximum mean cosine. The centroid is never used as an output."""
    if not items:
        raise ValueError("No pictures")
    n = len(items)
    if n == 1:
        return 0
    w = len(items[0][1])
    if not all(len(x) == w for _, x in items):
        raise ValueError("Mixed resolutions")
    x = np.unpackbits(np.frombuffer(b"".join(b for _, b in items), np.uint8)).reshape(
        n, -1
    )
    length = np.sqrt(x.sum(1, dtype=np.float64))
    if np.any(length == 0):
        raise ValueError("Blank example")
    # Score in linear time, without the N by N matrix of pairwise dots.
    # Recompute numerical ties from exact overlap counts.
    weights = x / length[:, None]
    scores = weights @ weights.sum(0)
    best = float(scores.max())
    tied = np.flatnonzero(scores >= best - 8 * (n + 8 * w) * np.spacing(best))
    if len(tied) == 1:
        return int(tied[0])
    from math import fsum

    area = x.sum(1, dtype=np.int64)

    def exact_order(i):
        overlap = x[:, x[i].astype(bool)].sum(1, dtype=np.int64)
        return fsum(overlap / np.sqrt(area * area[i]))

    return int(max(tied, key=exact_order))


def pictures(rows, out, stats):
    archive = defaultdict(list)
    for head, stage, source, loc, bits in rows:
        stats["training pictures" if source == "Hanziyuan" else "EVOBC pictures"] += 1
        if (
            not eligible(head)
            or stage not in v.STAGES
            or not any(bits)
            or not any(t != 255 for t in bits)
        ):
            stats["unusable pictures"] += 1
            continue
        archive[head, stage, source].append((loc, bits))
    marked = defaultdict(list)
    used = set()
    for head, stage, source in sorted(
        archive, key=lambda k: (k[0], list(v.STAGES).index(k[1]), k[2] == "Hanziyuan")
    ):
        if (head, stage) in used:
            continue
        used.add((head, stage))
        items = archive[head, stage, source]
        j = medoid(items)
        loc, bits = items[j]
        stats["chosen " + source] += 1
        marked[head].append(
            dict(
                c=head,
                stage=stage,
                source=source,
                location=loc,
                choice=j,
                variants=len(items),
                edition=ch.FORMAT,
                offset=out.tell(),
                size=len(bits),
                sha=digest(bits),
            )
        )
        out.write(bits)
    return marked


def create(root, sections, marks, stats):
    db = root / "catalogue.db"
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            "CREATE TABLE pages(name TEXT PRIMARY KEY, payload BLOB NOT NULL) WITHOUT ROWID"
        )
        for head in sorted(sections.keys() | marks.keys()):
            require(eligible(head), "Inexact heading")
            page = Page(
                head,
                tuple(sections.get(head, ())),
                tuple(marks.get(head, ())),
                digest(head.encode()),
            )
            raw = canonical(asdict(page))
            blob = zlib.compress(raw, 3)
            conn.execute("INSERT INTO pages VALUES (?, ?)", (head, blob))
            stats["titles"] += 1
            stats[f"{len(page.pictures)} pictured stages"] += 1
            if page.pictures:
                stats["pictured titles"] += 1
            if len(page.pictures) >= 2:
                stats["multiple stages"] += 1
            if any("Mandarin" in s["facts"] for s in page.sections):
                stats["Mandarin"] += 1
        conn.commit()
        require(
            conn.execute("pragma integrity_check").fetchall() == [("ok",)],
            "Bad catalogue",
        )
    finally:
        conn.close()
    return file_hash(db)


def verify(root, index, tiles, sections, marks):
    seen = 0
    end = 0
    with Shelf(
        root / "catalogue.db",
        sha256=index,
        tiles=root / "pictures.bits",
        tile_hash=tiles,
    ) as book, (root / "pictures.bits").open("rb") as f:
        for head in sorted(sections.keys() | marks.keys()):
            page = book.lookup(head)
            require(
                page is not None
                and page.head == head
                and page.pictures == tuple(marks.get(head, ()))
                and page.sections == tuple(sections.get(head, ())),
                f"Index did not round trip for {head!r}",
            )
            for item in page.pictures:
                n = item["size"]
                require(
                    item["c"] == head
                    and item["offset"] == end
                    and digest(f.read(n)) == item["sha"],
                    "Mismatched illustration",
                )
                end += n
                seen += 1
        require(not f.read(1), "Unreferenced pixels")
    return seen


def build(root):
    folder, old, archive, pins = verified()
    stats = Counter()
    sections = notes(folder, stats)
    art = root / "pictures.bits"
    with art.open("xb") as out:
        marks = pictures(historical(folder, old, archive), out, stats)
    tiles = file_hash(art)
    index = create(root, sections, marks, stats)
    checked = verify(root, index, tiles, sections, marks)
    require(checked == sum(len(v) for v in marks.values()), "Picture count")
    require(pins == verified()[3], "Source changed")
    result = dict(
        format=ch.FORMAT,
        use="private interactive reference",
        sources=pins,
        index=index,
        tiles=tiles,
        illustrations_checked=checked,
        counts=dict(sorted(stats.items())),
        bytes=(root / "catalogue.db").stat().st_size + art.stat().st_size,
    )
    (root / "edition.json").write_bytes(canonical(result) + b"\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ch.ROOT)
    dest = ap.parse_args().out
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stats = build(Path(tmp))
        Path(tmp).rename(dest)
    print(
        json.dumps(
            dict(pin=file_hash(dest / "edition.json"), **stats), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
