"""Print only the reserved passages. No model, question labels or answer file."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import sys

from PIL import Image, ImageFont, ImageDraw, ImageChops
from fontTools.ttLib import TTFont

from radial.stream_folio import Folio, Glyph
from radial.stream_shaping import Shaper
from research import reserve_stream_glance as roster
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha, FONTROOT

PUBLIC = roster.PUBLIC / "link"
PRIVATE = roster.PRIVATE / "link"
RESERVED = "20415eae00fa393e15cd84273440d4eb5ed5669714ea062f226d97cc775516fd"
PLAN = "dbdbe043386a33fd47ca2891f2ef5e3ca7b1645292a56a7b0bd505070984e903"
SCHEDULE = PUBLIC / "reservation.json"
REQUESTS = PRIVATE / "requests.json"
CLUSTERS = PRIVATE / "clusters.json"
BANK = PRIVATE / "cells.zip"
DIC = Path(find_spec("opencc").origin).parent / "dictionary"
FACES = (
    ("lato", FONTROOT / "truetype/lato/Lato-Regular.ttf", 0),
    ("ming", FONTROOT / "truetype/arphic/uming.ttc", 2),
    ("noto", FONTROOT / "opentype/noto/NotoSansCJK-Light.ttc", 3),
)
SOURCES = (
    "research/enroll_stream_links.py",
    "research/reserve_stream_glance.py",
    "radial/stream_folio.py",
    "radial/stream_shaping.py",
    "research/stream_legend.py",
)


def lists():
    return {f: sha(DIC / f) for f in ("STCharacters.txt", "TSCharacters.txt")}


def bindings():
    if not __debug__ or sha(PUBLIC / "design.md") != PLAN or sha(roster.REPORT) != RESERVED:
        raise ValueError("need fixed study and question reservation")
    if read(roster.REPORT)["bindings"] != roster.bindings():
        raise ValueError("old reservation invalid")
    return dict(
        plan=PLAN,
        reserved=RESERVED,
        lists=lists(),
        faces={name: [str(path.relative_to(FONTROOT)), i, sha(path)] for name, path, i in FACES},
        code={k: sha(k) for k in SOURCES},
    )


def unambiguous(forward, backward):
    # Reciprocal singleton rows and unique inverse. No phrase substitutions
    # and no admission for characters occurring in several retained pairs.
    proposals = [
        (c, r[0])
        for c, r in forward.items()
        if len(r) == 1 and len(c) == len(r[0]) == 1 and c != r[0] and backward.get(r[0]) == [c]
    ]
    freq = Counter(c for p in proposals for c in p)
    return {a: b for a, b in proposals if freq[a] == freq[b] == 1}


def variants():
    def table(name):
        result = {}
        for line in (DIC / name).read_text(encoding="utf-8-sig").splitlines():
            if line and not line.startswith("#"):
                letter, candidates = line.split("\t")
                assert letter not in result
                result[letter] = candidates.split()
        return result

    return unambiguous(table("STCharacters.txt"), table("TSCharacters.txt"))


def labels(shaped):
    return [shaped.text[a:b] for a, b in zip(shaped.offsets, shaped.offsets[1:])]


class Press:
    def __init__(self):
        self.fonts = []
        for name, path, index in FACES:
            with TTFont(str(path), fontNumber=index, lazy=True) as font:
                cmap = {k for k, v in font.getBestCmap().items() if v and font.getGlyphID(v) > 0}
                assert ord("A") in cmap or ord("日") in cmap
            face = ImageFont.truetype(str(path), 26, index=index, layout_engine=ImageFont.Layout.BASIC)
            self.fonts.append((name, face, cmap))

    @lru_cache(maxsize=32768)
    def render(self, c):
        if len(c) != 1 or c.isspace():
            return None
        for name, font, cmap in self.fonts:
            if ord(c) not in cmap:
                continue
            canvas = Image.new("L", (128, 128), 255)
            ImageDraw.Draw(canvas).text((48, 40), c, font=font, fill=0)
            bbox = ImageChops.invert(canvas).getbbox()
            if bbox is None:
                continue
            assert min(bbox[:2]) > 0 and max(bbox[2:]) < 128
            patch = canvas.crop(bbox)
            patch.thumbnail((30, 30), Image.Resampling.LANCZOS)
            tile = Image.new("L", (32, 32), 255)
            tile.paste(patch, ((32 - patch.width) // 2, (32 - patch.height) // 2))
            if tile.getextrema()[0] < 255:
                return Glyph.from_image(tile), name
        return None

    def replace(self, p, items, alternate, counts, catalogue):
        cells = []
        changed = []
        spelling = []
        for j, (g, c) in enumerate(zip(p.cells, items, strict=True)):
            chosen = alternate.get(c, c)
            mark = self.render(chosen)
            if chosen != c and mark is None:
                counts["alternate_unprintable"] += 1
                mark = self.render(c)
                chosen = c
            if chosen != c:
                changed.append(j)
            if mark is None:
                new = g
                why = "cluster" if len(c) != 1 else "space" if c.isspace() else "unavailable"
                counts["kept_" + why] += 1
            else:
                new, name = mark
                counts["printed_" + name] += 1
            counts["positions"] += 1
            counts["different"] += int(new != g)
            counts["converted"] += int(chosen != c)
            catalogue[new.digest].add(chosen)
            spelling.append(chosen)
            cells.append(new)
        return Folio(tuple(cells)), changed, spelling


def views(lang):
    return ("same", "across", "forms") if lang == "zh" else ("same", "across")


def selected():
    for info, q, p in roster.read_source(RESERVED, future=True):
        if info["panel"] == "reserve":
            yield info, q, p


def inputs(pin):
    if not __debug__ or sha(SCHEDULE) != pin:
        raise ValueError("unauthenticated printing plan")
    report = read(SCHEDULE)
    if (
        report["bindings"] != bindings()
        or sha(REQUESTS) != report["requests"]
        or sha(BANK) != report["bank"]
    ):
        raise ValueError("changed source")
    data = read(REQUESTS)
    with ZipFile(BANK) as z:
        bank = roster.restore(z)
    assert len(bank) == report["palette"]
    expansion = 0
    for j, ((old, q, p), item, row) in enumerate(zip(selected(), report["items"], data, strict=True)):
        assert old == item["parent"] and j == item["id"] and set(row) == set(views(old["language"]))
        for view in views(old["language"]):
            assert all(type(x) is int and 0 <= x < len(bank) for x in row[view])
            panel = Folio(tuple(bank[i] for i in row[view]))
            assert panel.fingerprint == item["views"][view] and len(panel) == len(p)
            if view == "same":
                assert panel == p
            yield (
                dict(
                    id=j,
                    language=old["language"],
                    group=old["group"],
                    index=old["index"],
                    view=view,
                    question=q.fingerprint,
                    passage=panel.fingerprint,
                ),
                q,
                panel,
                p,
            )
            expansion += 1
    assert expansion == report["n"]


def main(pin):
    t = perf_counter()
    cg = cpu()
    if pin != PLAN or any(x.exists() for x in (SCHEDULE, REQUESTS, BANK, CLUSTERS)):
        raise ValueError("check plan and preserve originals")
    bind = bindings()
    press = Press()
    engine = Shaper()
    _, b = roster.prior.census.screened(roster.SCREENED)
    candidates = {r["rank"]: r for r in b}
    assert len(b) == len(candidates)
    mapping = variants()
    summary = defaultdict(Counter)
    maps = defaultdict(lambda: defaultdict(set))
    book = roster.Palette()
    data = []
    packets = []
    keys = []
    for j, (meta, q, p) in enumerate(selected()):
        lang = meta["language"]
        src = candidates[meta["rank"]]
        assert src["group"] == meta["group"] and src["language"] == lang
        a, b = map(engine, (src["question"], src["context"]))
        assert a.cells == q and b.cells == p
        item = dict(id=j, parent=meta, views={})
        parts = labels(b)
        spelling = dict(question=labels(a), source=parts, offsets=b.offsets, variants=[], displayed={})
        row = {}
        for k in views(lang):
            key = lang + "_" + k
            counts = summary[key]
            catalogue = maps[key]
            counts["articles"] += 1
            if k != "same":
                v, changed, printed = press.replace(
                    p, parts, mapping if k == "forms" else {}, counts, catalogue
                )
                if changed:
                    assert k == "forms"
                    counts["with_changed_form"] += 1
                    spelling["variants"] = changed
                counts["with_print_change"] += int(v != p)
            else:
                v = p
                printed = parts
                counts["positions"] += len(parts)
                for c, g in zip(printed, p.cells, strict=True):
                    catalogue[g.digest].add(c)
            assert len(v) == len(p)
            row[k] = book.add(v)
            item["views"][k] = v.fingerprint
            spelling["displayed"][k] = printed
        data.append(item)
        packets.append(row)
        keys.append(spelling)
    assert len(data) == len({m["parent"]["group"] for m in data}) == 300
    for k, catalogue in maps.items():
        summary[k].update(
            unique_pixels=len(catalogue),
            collisions=sum(len(types) > 1 for types in catalogue.values()),
            most_spellings=max(map(len, catalogue.values())),
        )
    write(REQUESTS, packets)
    write(CLUSTERS, keys)
    book.export(BANK)
    cost = receipt(cg, t)
    assert cost["seconds"] < 5400 and cost["swap_bytes"] == 0 and bind == bindings()
    write(
        SCHEDULE,
        dict(
            bindings=bind,
            summary=summary,
            palette=len(book.cells),
            requests=sha(REQUESTS),
            bank=sha(BANK),
            clusters=sha(CLUSTERS),
            items=data,
            n=sum(len(row) for row in packets),
            form_correspondences=len(mapping),
            cost=cost,
        ),
    )
    print(sha(SCHEDULE), summary, cost, flush=True)
    print("actual image streams", sum(1 for _ in inputs(sha(SCHEDULE))), receipt(cg, t), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
