"""Prepare marked, unnamed and automatically read photographs before prediction."""

from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_STORED
from PIL import Image
from rapidfuzz.distance import Levenshtein
from radial.stream_folio import Folio
from tools import read_glyphs as scanner
from equisymbol.local_glyphs import message, symbols
from equisymbol.paired_stream import PairedStrip
from equisymbol.ink_translation.reading import Input
from research.ink_translation import read as old
from research.open_reading import reserve as letter
from . import study as s, course, extend, census
from .study import fi, c

FILES = "sources.zip"
DATA = "inputs.jsonl.gz"
GROUPS = ("typed", "drawn", "turned", "print")


def ask(rows):
    for x, h in zip(s.rows(rows, census.QUESTION), rows["roster"], strict=True):
        assert x["id"] == h["id"] and x["family"] == h["family"]
        assert census.identity(x["source"]) == h["source"]
        yield x


def substitute(ink, source, signs, shift):
    symbols_found = symbols.fields(source)
    ranks = symbols.resolve(k for _, _, k in symbols_found)[0]
    line = message.plain(ink, source)
    cells = []
    i = 0
    for (start, end, w), rank in zip(symbols_found, ranks, strict=True):
        cells.extend(line.reading.cells[i:start])
        glyph = signs[(shift + rank) % len(signs)]
        cells.append(glyph)
        i = end
    cells.extend(line.reading.cells[i:])
    x = Folio(tuple(cells))
    return PairedStrip(x, x)


def put(target, seen):
    def store(key, raw, suffix=".eqr"):
        assert c.digest(raw) == key
        if key + suffix not in seen:
            target.writestr(ZipInfo(key + suffix), raw)
            seen.add(key + suffix)
        return key

    return store


def get(source, key, suffix=".eqr"):
    raw = source.read(key + suffix)
    assert c.digest(raw) == key
    return raw


def setup():
    original = course.intake()
    extra = s.read("extension", course.EXTENSION)
    signs = extend.replay(extra["roster"])
    return original, signs


def make(text, ink, en, signs, store):
    typed = message.plain(ink, text)
    original = message.Message.read(ink, en, typed)
    keys = {}
    for j, pkt in enumerate(
        (typed, substitute(ink, text, signs, 0), substitute(ink, text, signs, 1))
    ):
        eqr = pkt.eqr
        row = message.Message.read(ink, en, eqr)
        assert row.run == original.run and row.occurrence == original.occurrence
        if j:
            for k, obj in enumerate(row.objects):
                assert obj.original == obj.reading and obj.reading.cells == (
                    signs[j - 1 + k],
                )
        keys[GROUPS[j]] = store(c.digest(eqr), eqr)
    assert len(set(keys.values())) == 3
    return keys


def main(course_pin):
    site = c.read(c.check(fi.earlier.path("site"), old.PAGE))
    t, b = s.begin(
        "pictures",
        *course.files(),
        s.R / "pictures.py",
        c.check(s.path("course"), course_pin),
        fi.initial.R / "read.py",
        fi.initial.E / "reading.py",
        Path("tools/read_glyphs.py"),
        *(p.relative_to(scanner.ROOT) for p in scanner.ENGINE),
        "equisymbol/open_reading/local.cjs",
        fi.earlier.path("site"),
        c.check(Path("docs") / site["spec"]["file"], site["spec"]["sha"]),
        "research/open_reading/reserve.py",
        letter.FACES["en"][0],
    )
    original, signs = setup()
    ink, en = course.pipeline()
    assert not any(message.a.pixels(v) in ink.inverse for v in signs)
    pipe = Input(fi.inventory())
    stats = Counter()
    entries = []
    seen = set()

    def collect(out):
        with scanner.Reader() as reader, ZipFile(
            out, "w", compression=ZIP_STORED
        ) as target:
            assert reader.model == fi.prior("inputs")["camera"] == site["spec"]["sha"]
            store = put(target, seen)
            for i, x in enumerate(ask(original)):
                prompt = x["source"]
                links = make(prompt, ink, en, signs, store)
                r = dict(id=x["id"], family=x["family"], links=links)
                if i < 128:
                    raw = letter.print_page(prompt, "en")
                    r["photo"] = store(c.digest(raw), raw, ".png")
                    ref = prompt.encode("ascii")
                    with Image.open(BytesIO(raw)) as image:
                        d = old.read(reader, pipe, image, ref, store, stats, "picture")
                    assert d["edits"] == Levenshtein.distance(ref, bytes(d["marks"]))
                    r["observation"] = d
                    links["print"] = d["packet"]
                entries.append(r)
                if (i + 1) % 64 == 0:
                    print("read", i + 1, dict(stats), flush=True)

    files = {FILES: c.install(s.W / FILES, collect), DATA: c.rows(s.W / DATA, entries)}
    sizes = Counter(name for x in entries for name in x["links"])
    assert len(entries) == 512 and sizes["print"] == 128
    s.finish(
        "pictures",
        t,
        b,
        course=course_pin,
        files=files,
        groups=sizes,
        readings=stats,
        engine=site["spec"]["sha"],
        assets=len(seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
