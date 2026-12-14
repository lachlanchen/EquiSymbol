"""Select different CBETA files and pictures before fitting. Store only hashes publicly."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image

from radial.stream_folio import Glyph, png
from radial.stream_tei import edition
from radial.stream_publication import SourceError
from research import prepare_stream_open_print as old
from research import stream_gaiji as cb
from research import fetch_stream_neighbors as fetch
from research.check_stream_open_neighbors import adjacent
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows

HERE = "research/reserve_stream_neighbors.py"
OPEN = "8d64ffa3f021a55d6f15515701fa861011bea6c03fc3934f9364e78a2ace44e9"
STORE = fetch.HOME / "material"
PUB = fetch.PUBLIC
OUT = PUB / "material.json"
PIXELS = STORE / "images.zip"
REF = STORE / "geometry.jsonl.gz"


def design():
    assert __debug__ and sha(PUB / "design.md") == fetch.DESIGN
    r = old.roster(OPEN)
    assert sha(old.REFERENCE) == r["reference"]
    assert sha(cb.SOURCES) == old.OLD
    assert sha(cb.TRUTH) == read(cb.SOURCES)["private_truth"]
    return dict(
        design=fetch.DESIGN,
        previous=[OPEN, old.OLD],
        xml=fetch.REPO,
        tree=fetch.TREE,
        art=cb.HAN,
        code={
            s: sha(s)
            for s in [
                HERE,
                fetch.HERE,
                old.HERE,
                "research/stream_gaiji.py",
                "research/stream_inline_material.py",
                "research/check_stream_open_neighbors.py",
                "radial/stream_folio.py",
                "radial/stream_publication.py",
                "radial/stream_tei.py",
            ]
        },
    )


def paragraph(body, images):
    return cb.digest(body.encode()), tuple(images)


class Print:
    def __init__(self):
        self.art = cb.Art()
        self.cache = {}
        self.historical = set()
        self.used = set()
        self.visited = set()
        self.scans = set()
        for row in read(cb.TRUTH):
            self.historical.update(a["bitmap"] for a in row["original"])
            self.used.add((row["text"], tuple(a["addr"] for a in row["original"])))
            self.scans.add(row["source"])
        for row in load_rows(old.REFERENCE, read(old.ROSTER)["reference"]):
            self.scans.add(row["key"])
            if "art" in row:
                self.historical.update(a["bitmap"] for a in row["art"])
                self.used.add(paragraph(row["text"], [a["addr"] for a in row["art"]]))
        assert len(self.historical) == 119

    def art_at(self, k):
        if k not in self.cache:
            raw = self.art[k]
            with Image.open(BytesIO(raw)) as f:
                g = Glyph.from_image(f)
            self.cache[k] = dict(bitmap=g.digest, addr=k, file=cb.digest(raw), size=[g.width, g.height])
        return self.cache[k]

    def paint(self, id_, row, stats):
        try:
            art = [self.art_at(k) for k in row.sources]
        except KeyError:
            stats["unresolved"] += 1
            return
        if any(a["bitmap"] in self.historical for a in art):
            stats["old_picture"] += 1
            return
        a, boxes = cb.reflow(self.art, dict(text=row.text, drawings=art), cb.SANS, 24)
        if a.size > 2000000:
            stats["oversize"] += 1
            return
        ink = [cb.tight(a, t) for t in boxes]
        assert len(ink) == len(art)
        if not all(ink):
            stats["blank"] += 1
            return
        png_bytes = png(Image.fromarray(a))
        key = cb.digest(png_bytes)
        if key in self.scans:
            stats["other_view"] += 1
            return
        return (
            dict(
                idx=id_,
                key=key,
                ink=ink,
                boxes=boxes,
                art=art,
                text=cb.digest(row.text.encode()),
                extent=len(row.text),
                close=[adjacent(ink, i) for i in range(len(ink))],
            ),
            png_bytes,
        )

    def candidates(self, raw, stats):
        try:
            ed = edition(raw, self.art)
        except SourceError:
            stats["unsupported_file"] += 1
            return []
        ordinary = {}
        adjacent_pages = []
        other = []
        for k, row in enumerate(ed.book.entries):
            stats["paragraphs"] += 1
            if row.issue:
                stats["unsupported"] += 1
                continue
            if not 20 <= len(row.text) <= 180 or len(row.sources) > 32:
                stats["length"] += 1
                continue
            addr = paragraph(row.text, row.sources)
            if addr in self.visited or addr in self.used:
                stats["duplicate"] += 1
                continue
            self.visited.add(addr)
            if not row.sources:
                ordinary[k] = row
                continue
            if len(adjacent_pages) >= 12 and len(other) >= 6:
                stats["both_full"] += 1
                continue
            if len(other) >= 6 and len(row.sources) == 1:
                stats["apart_full"] += 1
                continue
            proposal = self.paint(k, row, stats)
            if not proposal:
                continue
            a, _ = proposal
            close = any(a["close"])
            if close and len(adjacent_pages) < 12:
                adjacent_pages.append(proposal)
            elif not close and len(other) < 6:
                other.append(proposal)
            else:
                stats["stratum_full"] += 1
        pairs = []
        for pos in adjacent_pages + other:
            if pos[0]["key"] in self.scans:
                stats["duplicate_print"] += 1
                continue
            self.scans.add(pos[0]["key"])
            while ordinary:
                best = min(ordinary, key=lambda j: (abs(pos[0]["extent"] - len(ordinary[j].text)), j))
                neg = self.paint(best, ordinary.pop(best), stats)
                if not neg:
                    continue
                self.scans.add(neg[0]["key"])
                pairs.append((pos, neg))
                stats["close_sites"] += sum(pos[0]["close"])
                stats["sites"] += len(pos[0]["ink"])
                stats["close_pages"] += int(any(pos[0]["close"]))
                stats["pairs"] += 1
                break
            else:
                stats["no_comparator"] += 1
        return pairs


def tally(rows):
    figs = [a["bitmap"] for r in rows for a in r["art"]]
    close = [a["bitmap"] for r in rows for a, c in zip(r["art"], r["close"], strict=True) if c]
    groups = {r["group"] for r in rows if any(r["close"])}
    return dict(
        pairs=len(rows) // 2,
        works=len(set(r["group"] for r in rows)),
        sites=len(figs),
        distinct=len(set(figs)),
        close=len(close),
        apart=len(figs) - len(close),
        close_distinct=len(set(close)),
        close_pages=sum(any(r["close"]) for r in rows),
        close_files=len(groups),
    )


def enough(t, n, p, g):
    return t["close"] >= n and t["close_pages"] >= p and t["close_files"] >= g


def main(pin):
    cg = cpu()
    start = perf_counter()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication

    app = QApplication([])
    assert __debug__ and app and pin == fetch.DESIGN and not OUT.exists() and not STORE.exists()
    binding = design()
    cb.material()
    book = Print()
    files = {}
    rounds = []
    rows = []
    fetch.HOME.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=fetch.HOME) as d:
        target = Path(d)
        with ZipFile(target / PIXELS.name, "w") as z:
            for ix, round_ in enumerate(fetch.plan(), 1):
                for item in round_:
                    raw = fetch.get(item)
                    name = item["path"]
                    count = Counter()
                    pairs = book.candidates(raw, count)
                    files[name] = dict(
                        round=ix,
                        size=len(raw),
                        sha1=item["sha"],
                        sha256=sha256(raw).hexdigest(),
                        counts=count,
                    )
                    for pair in pairs:
                        for record, png_data in pair:
                            z.writestr(ZipInfo(record["key"]), png_data)
                            rows.append(dict(id=len(rows), group=name, **record))
                    print(
                        ix,
                        name,
                        count["pairs"],
                        count["close_sites"],
                        len(rows),
                        round(perf_counter() - start, 2),
                        flush=True,
                    )
                r = tally(rows)
                rounds.append(r)
                if enough(r, 96, 32, 8):
                    break
        assert len(set(r["key"] for r in rows)) == len(rows)
        assert not book.historical.intersection(a["bitmap"] for r in rows for a in r["art"])
        ref = save_rows(target / REF.name, rows)
        assert rows == list(load_rows(target / REF.name, ref))
        with ZipFile(target / PIXELS.name) as z:
            assert z.namelist() == [r["key"] for r in rows]
            for k in z.namelist():
                assert cb.digest(z.read(k)) == k
        assert design() == binding
        target.rename(STORE)
    summary = tally(rows)
    payload = dict(
        bindings=binding,
        files=files,
        rounds=rounds,
        summary=summary,
        qualified=enough(summary, 48, 16, 5),
        excluded_history=len(book.historical),
        keys=[r["key"] for r in rows],
        reference=ref,
        images=sha(PIXELS),
        cost=receipt(cg, start),
    )
    write(OUT, payload)
    print(sha(OUT), summary, flush=True)


def authenticate(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("supply external source pin")
    r = read(OUT)
    assert r["bindings"] == design() and sha(PIXELS) == r["images"]
    return r


def pictures(pin):
    p = authenticate(pin)
    with ZipFile(PIXELS) as z:
        assert p["keys"] == z.namelist()
        for k in p["keys"]:
            raw = z.read(k)
            assert cb.digest(raw) == k
            yield k, raw


if __name__ == "__main__":
    main(*sys.argv[1:])
