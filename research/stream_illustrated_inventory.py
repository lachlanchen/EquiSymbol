"""Find unseen historical drawings with an addressed article before consulting any model."""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import sys
import unicodedata
import numpy as np
import orjson
from PIL import Image

from radial.stream_atlas import normalize
from radial.stream_edition import CAPTIONS, portfolio
from radial.stream_folio import Glyph
from research import stream_excerpt_panel as previous
from research import stream_dialogue_data as training
from research import stream_dialogue_panel as panel
from research.stream_legend import EVIDENCE, ROOT, read, write, sha
from research.stream_shelf import reader, PRINT, INVENTORY, PUBLIC, STAGES
from research.stream_history_pairs import h
from research.emit_stream_inline import cpu, receipt

OUT = EVIDENCE / "illustrated-dialogue"
STORE = ROOT / "illustrated-dialogue"
PLAN = OUT / "inventory.md"
COUNTS = OUT / "counts.json"
ADMITTED = STORE / "admitted.json"
FOUND = STORE / "library.json"
SEAL = "c291e94909e76c51aa2f899fc5090b4dd8792b2997081ec9ee48b0f7ad6173f1"
LOCK = {
    PLAN: SEAL,
    previous.REPORT: "615bfd850289c7fdb339bcb114da927dd20fa179f5d4621963d5964981669026",
    INVENTORY: "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2",
    PUBLIC / "dev.json": "c4397800d86aab2ce05fabd9e3abcf7f1ae2cbd2165c771c42c5f21a12e4fb52",
    training.SOURCE: "35520bd7aa3690ed6e308d1dee502ee7e515151f06af17c12055943008c94512",
    previous.OUT / "controls.json": "d578361e42a1576d7fdc736270ac63dffa33a428658b63ac93974c9316fd2476",
}


def fixed():
    b = panel.bindings()
    for item, digest in LOCK.items():
        if sha(item) != digest:
            raise ValueError(f"source changed {item}")
        b[str(item)] = digest
    a = read(training.SOURCE)["assets"]
    files = {
        previous.BLOCK: read(previous.REPORT)["blocks"],
        training.MEM / "index.npy": a["index.npy"],
        training.MEM / "ink.npy": a["ink.npy"],
    }
    for k in ["fit", "dev"]:
        for suffix in [".bits", ".jsonl"]:
            files[PRINT / (k + suffix)] = read(INVENTORY)["files"][k + suffix]
    if any(sha(f) != key for f, key in files.items()):
        raise ValueError("unverified data")
    for f in [
        Path(__file__).resolve().relative_to(Path.cwd()),
        "radial/stream_reading_room.py",
        "research/stream_excerpt_panel.py",
        "research/stream_dialogue_data.py",
        "radial/stream_shelf.py",
    ]:
        b[str(f)] = sha(f)
    return b


def archive(part):
    with (PRINT / (part + ".bits")).open("rb") as f, (PRINT / (part + ".jsonl")).open("rb") as rows:
        for row in map(orjson.loads, rows):
            n = row["size"]
            side = {128: 32, 512: 64}[n]
            f.seek(row["offset"])
            ink = f.read(n)
            assert len(ink) == n and h(ink) == row["sha"]
            bitmap = np.unpackbits(np.frombuffer(ink, dtype=np.uint8)).reshape(side, side)
            pixels = (1 - bitmap) * 255
            yield row, pixels, h(normalize(pixels).tobytes())


def novel(omit):
    known = set(omit["planes"])
    other = np.load(training.MEM / "ink.npy", mmap_mode="r", allow_pickle=False)
    known.update(h(v.tobytes()) for v in other)
    bitmaps = set()
    counts = Counter()
    for row, _, view in archive("fit"):
        known.add(view)
        bitmaps.add(row["sha"])
        counts["fit_positions"] += 1
    print("fit", len(bitmaps), len(known), flush=True)
    pages = defaultdict(dict)
    for row, pixels, view in archive("dev"):
        counts["dev_positions"] += 1
        k = row["stage"]
        if k < 0 or STAGES[k] not in CAPTIONS:
            continue
        stage = STAGES[k]
        c = row["c"]
        counts["dated"] += 1
        if row["sha"] in bitmaps:
            counts["identical_fit"] += 1
            continue
        if view in known:
            counts["normalized_fit_or_excluded"] += 1
            continue
        if stage in pages[c]:
            continue
        g = Glyph.from_image(Image.fromarray(pixels))
        assert panel.plane(g) == view
        if g.digest in omit["raw"]:
            counts["raw_exclusion"] += 1
            continue
        item = {j: row[j] for j in ("c", "offset", "link", "source", "size", "sha")}
        pages[c][stage] = dict(item, stage=stage, archive="dev", digest=g.digest, plane=view)
    rows = {c: [v[stage] for stage in CAPTIONS if stage in v] for c, v in sorted(pages.items()) if v}
    counts["with_any"] = len(rows)
    counts["with_two"] = sum(len(v) >= 2 for v in rows.values())
    counts["pictures"] = sum(len(v) for v in rows.values())
    return rows, dict(counts)


def exposures():
    records = np.load(training.MEM / "index.npy", allow_pickle=False)
    keep = set(map(int, records[records["task"] < len(training.TASKS) - len(training.m.TASKS)]["row"]))
    native = set()
    adapted = set()
    with panel.PRIOR.open("rb") as f:
        for i, x in enumerate(map(orjson.loads, f)):
            native.add(x["group"])
            if i in keep:
                adapted.add(x["group"])
    assert len(adapted) == read(training.SOURCE)["families"]
    return native, adapted


def select(candidates, limit=128):
    pictures = set()
    planes = set()
    families = set()
    keep = []
    stats = Counter()
    for r in sorted(candidates, key=lambda x: (x["rank"], x["head"])):
        ds = r["images"]
        vs = r["planes"]
        if len(ds) != len(set(ds)) or len(vs) != len(set(vs)):
            stats["alias"] += 1
            continue
        if r["family"] in families:
            stats["repeat"] += 1
            continue
        if pictures.intersection(ds) or planes.intersection(vs):
            stats["shared"] += 1
            continue
        families.add(r["family"])
        pictures.update(ds)
        planes.update(vs)
        keep.append(r)
    stats["available"] = len(keep)
    return keep[:limit], stats


def roster(part, pages, omit, exposed):
    native, adapted = exposed
    blocked = set(omit["families"])
    seen = set(omit["heads"])
    controls = {x["record"] for x in read(previous.OUT / "controls.json")["roster"]}
    count = Counter()
    src = []
    with reader(part, pictures=False) as book:
        for c, v in pages.items():
            if len(v) < 2 or len(c) != 1 or not c.isprintable() or unicodedata.normalize("NFKC", c) != c:
                continue
            page = book.lookup(c)
            if not page or page.head != c:
                continue
            count["titles"] += 1
            rec = h(page.text())
            if page.group in blocked or h(c) in seen or rec in controls:
                count["old"] += 1
                continue
            count["eligible_title"] += 1
            tone, statement, _ = panel.edition.references(page)
            count["tone"] += int(tone is not None)
            count["formation"] += int(statement is not None)
            if tone is None or statement is None:
                continue
            assert portfolio(replace(page, pictures=tuple(v))) == tuple(v)
            rank = h("joint-read/849210/" + page.group + "/" + c)
            src.append(
                dict(
                    head=c,
                    family=page.group,
                    rank=rank,
                    images=[u["digest"] for u in v],
                    planes=[u["plane"] for u in v],
                    record=rec,
                    native=page.group in native,
                    partner=page.group in adapted,
                )
            )
    count["articles"] = len(src)
    out, dropped = select(src)
    count.update(dropped)
    count["candidate_families"] = len(out)
    count["native_writer_exposure"] = sum(r["native"] for r in out)
    count["partner_writer_exposure"] = sum(r["partner"] for r in out)
    return out, dict(count)


def main(pin):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and pin == SEAL and not any(p.exists() for p in (FOUND, ADMITTED, COUNTS))
    b = fixed()
    omit = read(previous.BLOCK)
    historic = exposures()
    pages, stats = novel(omit)
    chosen = None
    selected = []
    tables = {}
    for part in ("dev", "fit"):
        rows, summary = roster(part, pages, omit, historic)
        tables[part] = summary
        if chosen is None and len(rows) >= 32:
            chosen = part
            selected = rows
    assert fixed() == b
    STORE.mkdir(exist_ok=True, parents=True)
    write(FOUND, pages)
    write(ADMITTED, selected)
    write(
        COUNTS,
        dict(
            bindings=b,
            archives=stats,
            articles=tables,
            selected=chosen,
            n=len(selected),
            library=sha(FOUND),
            admitted=sha(ADMITTED),
            cost=receipt(cg, start),
        ),
    )
    print(sha(COUNTS), stats, tables, chosen, len(selected), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
