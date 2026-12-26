"""Select unmarked passages by source address and font coverage before any generation."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
import re
import json
from urllib.parse import unquote

from fontTools.ttLib import TTFont
from lxml import etree
from PIL import Image, ImageFont, ImageDraw
from radial.stream_folio import png
from equisymbol.visual_dialogue import reading
from research.recent_reading import prepare as overlap
from . import study as s
from .study import c

TITLES = "孔子家語 明夷待訪錄 今本竹書紀年 西京雜記（四庫全書本） 夢溪筆談 佛國記 荀子 韓非子 國語 呂氏春秋 墨子 孟子 論語 周易 尉繚子 鬼谷子 維摩詰所說經 六祖壇經 司馬法 孫子兵法".split()
FILES = {
    "serif": ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 3),
    "kai": ("/usr/share/fonts/truetype/arphic/ukai.ttc", 0),
}
AREA = (1088, 480)
END = set("。！？")
FOLLOW = set("』」”’）】")
ALLOWED = set("《》〈〉「」『』“”‘’（）()！？，。、；：—…·．－～‧﹁﹂﹃﹄？！")
PARSE = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
TEXT = s.W / "passages.json"
PAGES = s.W / "images"


def editions():
    titles = defaultdict(list)
    for p in sorted(s.WORKS.glob("**/*-Wikisource.epub")):
        t = p.stem.removesuffix("-Wikisource")
        if p.parent.name in ("zh-wikisource", "zh-wikisource-export") and t in TITLES:
            titles[t].append(p)
    assert len(titles) == len(TITLES) == len(set(TITLES))
    choices = {}
    for t, opts in titles.items():
        selected = [p for p in opts if p.parent.name == "zh-wikisource-export"] or opts
        if len(selected) != 1:
            raise ValueError("Ambiguous book title " + t)
        choices[t] = selected[0]
    return choices


def document(source):
    return etree.fromstring(source, parser=PARSE)


def inspect(p):
    with ZipFile(p) as z:
        opf = "OPS/content.opf"
        r = document(z.read(opf))
        meta = r.find("{*}metadata")
        href = meta.findtext("{*}identifier")
        if not href.startswith("https://zh.wikisource.org/wiki/"):
            raise ValueError("Wrong edition")
        return dict(
            file=p.name,
            sha256=c.sha(p),
            title=meta.findtext("{*}title"),
            link=href,
            name=unquote(href.split("/wiki/")[1]),
            revision=meta.findtext("{*}meta"),
        )


def chapters(p):
    with ZipFile(p) as z:
        r = document(z.read("OPS/content.opf"))
        hrefs = {x.get("id"): x.get("href") for x in r.find("{*}manifest")}
        for element in r.find("{*}spine"):
            key = unquote(hrefs[element.get("idref")])
            if re.match(r"^c\d+_.*\.xhtml$", key):
                src = z.read("OPS/" + key)
                yield key, c.digest(src), document(src)


def clean(text):
    return "".join(
        x for x in text if not x.isspace() and x not in "\ufeff\u200b\u200e\u200f"
    )


def paragraph(node):
    def visible(e):
        yield e.text or ""
        for x in e:
            if (
                isinstance(x.tag, str)
                and etree.QName(x).localname
                not in (
                    "a-note",
                    "small",
                    "sup",
                    "sub",
                    "table",
                    "style",
                    "script",
                    "rt",
                    "rp",
                    "annotation",
                    "aside",
                )
                and "reference" not in x.get("class", "")
                and "display:none" not in x.get("style", "").replace(" ", "")
            ):
                yield from visible(x)
            yield x.tail or ""

    line = clean("".join(visible(node)))
    return (
        line if all(("\u3400" <= x <= "\u9fff") or x in ALLOWED for x in line) else None
    )


def segments(doc):
    chunk = []
    previous = None
    for pos, p in enumerate(doc.findall(".//{*}p")):
        if chunk and (p.getprevious() != previous or clean(previous.tail or "")):
            yield chunk
            chunk = []
        previous = p
        skip = any(
            etree.QName(k).localname
            in ("table", "aside", "nav", "footer", "li", "small", "blockquote")
            for k in p.iterancestors()
        )
        line = paragraph(p) if not skip else None
        if line:
            chunk.append((pos, line))
        else:
            if chunk:
                yield chunk
            chunk = []
    if chunk:
        yield chunk


def first(line, lo, hi):
    for k, x in enumerate(line[:hi], 1):
        if x in END and k >= lo:
            while k < len(line) and line[k] in FOLLOW:
                k += 1
            return k if k <= hi else 0
    return 0


@lru_cache()
def inventory(face):
    path, index = FILES[face]
    with TTFont(path, fontNumber=index, lazy=True) as table:
        supported = frozenset(map(chr, table.getBestCmap()))
    return supported, ImageFont.truetype(
        path, size=31, index=index, layout_engine=ImageFont.Layout.BASIC
    )


@lru_cache(maxsize=30000)
def tile(face, x):
    chars, font = inventory(face)
    if x not in chars:
        return None
    mask = Image.new("L", (40, 40), 0)
    ImageDraw.Draw(mask).text((20, 20), x, fill=255, font=font, anchor="mm")
    return mask if mask.getbbox() is not None else None


def print_page(line="", face="serif"):
    if len(line) > 240:
        raise ValueError("Prefix too long")
    canvas = Image.new("RGB", AREA, "white")
    for k, x in enumerate(line):
        mask = tile(face, x)
        if mask is None:
            raise ValueError("Missing physical type")
        i, j = k % 24, k // 24
        canvas.paste(
            (0, 0, 0), (64 + i * 40, 40 + j * 40, 104 + i * 40, 80 + j * 40), mask
        )
    return png(canvas)


def chosen(chunks):
    for group in chunks:
        for i, (start, _) in enumerate(group):
            bits = ""
            for _, part in group[i:]:
                bits += part
                if len(bits) > 392:
                    break
            a = first(bits, 160, 240)
            b = first(bits[a:], 64, 152) if a else 0
            if b and all(
                tile(f, x) is not None for f in s.FACES for x in set(bits[: a + b])
            ):
                return start, bits[:a], bits[a : a + b]


def short():
    kept = []
    reports = []
    for t, p in sorted(editions().items(), key=lambda i: c.digest("book-page|" + i[0])):
        book = inspect(p)
        options = {}
        seen = Counter()
        for key, sha, doc in chapters(p):
            candidate = chosen(segments(doc))
            if candidate:
                pos, s1, s2 = candidate
                rank = c.digest("continuation|" + t + "|" + s1)
                seen[rank] += 1
                options[rank] = dict(
                    title=t,
                    entry=key,
                    digest=sha,
                    start=pos,
                    prefix=s1,
                    successor=s2,
                    rank=rank,
                )
        ranks = sorted(k for k, v in seen.items() if v == 1)
        reports.append(
            dict(
                work=t, source=book, unique=len(ranks), duplicate=len(seen) - len(ranks)
            )
        )
        if ranks:
            kept.append(options[ranks[0]])
    return kept, reports


def screen(kept):
    wanted = defaultdict(set)
    prior = c.check(s.ARCHIVE, s.OLD)
    old_titles = set()
    for row in kept:
        for field in ("prefix", "successor"):
            for token in overlap.excerpts(row[field]):
                wanted[token].add(row["title"])
    found = Counter()
    for line in prior.open():
        x = json.loads(line)
        old_titles.add(x["source_title"])
        for w in overlap.excerpts(x["text"]):
            if w in wanted:
                found.update(wanted[w])
    assert len(old_titles) == 16 and not set(TITLES).intersection(old_titles)
    hits, course = overlap.scan(wanted)
    inter = set().union(*(v for v in wanted.values() if len(v) > 1))
    return dict(
        prior=found,
        training=hits,
        shared=sorted(inter),
        screened=len(wanted),
        course=course,
    )


def choose():
    options, log = short()
    stats = screen(options)
    skip = set().union(*(stats[k] for k in ("prior", "training", "shared")))
    survivors = [row for row in options if row["title"] not in skip]
    return survivors[:16], log, stats


def material(rows):
    blanks = print_page()
    result = {c.digest(blanks): blanks}
    cases = []
    for i, row in enumerate(rows):
        paths = {}
        for f in s.FACES:
            raw = print_page(row["prefix"], f)
            h = c.digest(raw)
            assert h not in result
            paths[f] = h
            result[h] = raw
        base = {k: v for k, v in row.items() if k not in ("prefix", "successor")}
        for field in ("prefix", "successor"):
            text = row[field]
            folio = reading.spelled(text)
            base[field] = dict(
                count=len(text), sha=c.digest(text), ink=folio.fingerprint
            )
        cases.append(dict(**base, ordinal=i, prints=paths))
    return dict(
        cases=cases,
        books=len(cases),
        images=len(result),
        blank=c.digest(blanks),
        size=AREA,
    ), result


def main():
    t = s.begin("panel")
    b = s.bind(
        s.R / "books.py",
        "research/recent_reading/prepare.py",
        c.M / "reading.py",
        c.M / "ink.py",
    )
    rows, log, stats = choose()
    print("eligible", [(r["work"], r["unique"]) for r in log], stats, flush=True)
    assert len(rows) >= 2
    info, images = material(rows)
    PAGES.mkdir(exist_ok=False)
    for h, raw in images.items():
        (PAGES / (h + ".png")).write_bytes(raw)
    private = c.save(TEXT, rows)
    s.publish(
        "panel",
        t,
        b,
        **info,
        selection=log,
        overlap=stats,
        private=private,
        fonts={k: [Path(f).name, i, c.sha(f)] for k, (f, i) in FILES.items()},
        descriptive=len(rows) < 12,
        archive=s.OLD,
    )


if __name__ == "__main__":
    main()
