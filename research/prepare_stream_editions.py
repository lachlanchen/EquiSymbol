"""Reserve two anonymous editions of each mixed passage using source images only."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import gzip
import struct
import sys

import numpy as np
from PIL import Image

from radial.stream_folio import Glyph, Folio
from radial.stream_exchange import dumps
from radial.stream_reading_pixels import glyph_views
from radial.stream_selection_base import lexicon
from research import paint_stream_reading_layer as deck
from research import stream_heritage as historical
from research import cases_stream_visual_selection as cases
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

OUT = cases.panel.OUT / "attention" / "editions"
LOCAL = cases.panel.HERE / "attention" / "editions"
EMNIST = Path(".local/stream-v1/ink-shift/EMNIST/gzip.zip")
PLAN = OUT / "design.md"
BOOK = OUT / "sources.json"
RULE = "0203109e88c5894c3abfaae6f97adc88b117c4f254156f987f585c87676baa53"
ARCHIVE = "fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e"
INVENTORY = "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2"
SURFACE = "9cd267c9dab52712a17c23bb10005376965166cc919bf637c5d34814328862e6"
PAINT = "49cc9977112cbca6a262332f6601f216b73db9b1cdc6b86580b35989f12ee2d3"
SCRIPT = "research/prepare_stream_editions.py"
EDITIONS = ("matched", "cipher")


def stamp(what, doc, c):
    s = "|".join(["editions/1", what, str(doc), c])
    return int(sha256(s.encode()).hexdigest(), 16)


def bindings():
    fixed = {
        str(k): v
        for k, v in [
            (PLAN, RULE),
            (EMNIST, ARCHIVE),
            (historical.TEMP, INVENTORY),
            (cases.PASSAGES, SURFACE),
            (deck.RECORD, PAINT),
        ]
    }
    if not __debug__ or not all(sha(k) == v for k, v in fixed.items()):
        raise ValueError("Check signatures for handwriting and letter sources")
    return fixed | {
        p: sha(p)
        for p in (
            SCRIPT,
            "research/stream_heritage.py",
            "research/cases_stream_visual_selection.py",
            "radial/stream_tape.py",
            "radial/stream_folio.py",
            "radial/stream_exchange.py",
            "radial/stream_reading_pixels.py",
            "research/paint_stream_reading_layer.py",
        )
    }


class Hands:
    def __init__(self):
        self.rows = defaultdict(list)
        with ZipFile(EMNIST) as f:
            prefix = "gzip/emnist-byclass-"
            table = f.read(prefix + "mapping.txt").splitlines()
            codes = {int(i): chr(int(j)) for i, j in (s.split() for s in table)}
            heads = gzip.decompress(f.read(prefix + "test-labels-idx1-ubyte.gz"))
            tiles = gzip.decompress(f.read(prefix + "test-images-idx3-ubyte.gz"))
        tag, n = struct.unpack(">II", heads[:8])
        assert tag == 2049 and n == len(heads) - 8 == 116323
        assert struct.unpack(">4I", tiles[:16]) == (2051, n, 28, 28)
        self.pictures = np.frombuffer(tiles, "u1", offset=16).reshape(n, 28, 28)
        for index, x in enumerate(heads[8:]):
            self.rows[codes[x]].append(index)
        assert len(self.rows) == 62

    def glyph(self, i):
        b = self.pictures[i]
        c = Glyph.from_image(Image.fromarray(255 - b.T))
        return c, dict(source="EMNIST", index=i, original=sha256(b.tobytes()).hexdigest())


class Old:
    def __init__(self):
        self.rows = defaultdict(list)
        meta = read(historical.TEMP)
        for f in ("test.bits", "test.jsonl"):
            assert sha(historical.TARGET / f) == meta["files"][f]
        self.items = list(historical.roster("test"))
        assert len(self.items) == 13701
        for i, r in enumerate(self.items):
            assert r["source"] in ("hanziyuan", "evobc", "obimd")
            self.rows[r["c"]].append(i)

    def glyph(self, i):
        r = self.items[i]
        with (historical.TARGET / "test.bits").open("rb") as f:
            c = Glyph.from_image(historical.original(f, r))
        return c, dict(source=r["source"], index=i, original=r["sha"])


def edits(bank, doc, text):
    codes = sorted(bank.rows)
    swap = dict(zip(codes, codes[1:] + codes[:1], strict=True))
    chosen = {}
    for ch in sorted(set(text) & set(codes)):
        if stamp("choose", doc, ch) % 5:
            continue
        options = []
        for key in (ch, swap[ch]):
            r = bank.rows[key]
            i = r[stamp("sample", doc, ch) % len(r)]
            tile, ref = bank.glyph(i)
            assert tile.text is tile.suggested is tile.confidence is None
            options.append((tile, ref))
        assert ch != swap[ch]
        chosen[ch] = tuple(options)
    return chosen


def apply(original, text, mapping, view):
    assert len(text) == len(original)
    return Folio(
        tuple(
            mapping[c][view][0] if c in mapping else g for c, g in zip(text, original.cells, strict=True)
        )
    )


def exact(a, b):
    return (a.width, a.height, a.rgba) == (b.width, b.height, b.rgba)


def pack(joint, f, seen, shape):
    wire = dumps(joint.encode(shape))
    key = cases.h(wire)
    result = cases.checked(joint, wire)
    assert shape.fingerprint == result.fingerprint and all(
        exact(a, b) for a, b in zip(shape.cells, result.cells, strict=True)
    )
    if key not in seen:
        f.writestr(ZipInfo(key), wire)
        seen.add(key)
    return key


def overlap(needed):
    """Physical summary before any label enters. Both 48-pixel views must match."""
    found = Counter()
    label = set()
    checked = 0
    data = read(deck.RECORD)
    for name, *_ in deck.TYPE:
        src = deck.FOLDER / (name + ".npz")
        assert sha(src) == data["files"][src.name]
        with np.load(src, allow_pickle=False) as z:
            ix = z["indices"]
            pixels = z["pixels"]
        assert len(ix) == len(pixels)
        label.update(ix.tolist())
        for tile in pixels:
            h = sha256(tile.tobytes()).hexdigest()
            if h in needed:
                found[h] += 1
        checked += len(ix)
    assert checked == data["fit_images"] and len(label) == 34840
    return dict(
        labels=len(label),
        images=checked,
        distinct_marks=len(needed),
        matching_marks=len(found),
        occurrences=sum(needed[k] for k in found),
    )


def build(folder, banks, roster, mixed, joint):
    seen = set()
    addresses = []
    drawn = {"zh": set(), "en": set()}
    counts = defaultdict(Counter)
    sources = defaultdict(Counter)
    key_counts = Counter()
    with ZipFile(folder / "pages.zip", "x") as archive:
        for page in roster:
            if page["track"] != "new":
                continue
            doc = page["index"]
            lang = page["language"]
            text = page["context"]
            questions = page["questions"]
            edit = edits(banks[lang], doc, text + "".join(questions))
            for c, choices in edit.items():
                for j, (g, r) in enumerate(choices):
                    assert joint.known(g) is None
                    key_counts[cases.h(np.array(glyph_views(g)).tobytes())] += 1
                    drawn[lang].add((g.width, g.height, g.rgba))
                    sources[lang][EDITIONS[j] + "_" + r["source"]] += 1
            tally = counts[lang]
            tally["articles"] += 1
            tally["changed_articles"] += int(bool(edit))
            tally["types_across_articles"] += len(edit)
            tally["article_cells"] += len(text)
            tally["changed_article_cells"] += sum(c in edit for c in text)
            links = {c: [d for _, d in choices] for c, choices in edit.items()}
            for side, q in enumerate(questions):
                i = doc * 6 + 2 + side
                a = mixed[i]
                assert (a["document"], a["pair"], a["view"]) == (doc, side, "mixed")
                question, article = cases.case(joint, a)
                tally["question_cells"] += len(q)
                tally["changed_question_cells"] += sum(c in edit for c in q)
                variants = {}
                for n, view in enumerate(EDITIONS):
                    x, y = apply(question, q, edit, n), apply(article, text, edit, n)
                    variants[view] = {
                        "question": pack(joint, archive, seen, x),
                        "source": pack(joint, archive, seen, y),
                    }
                    assert all(
                        (not exact(g, h)) == (c in edit)
                        for o, t, e in ((question, q, x), (article, text, y))
                        for c, g, h in zip(t, o.cells, e.cells, strict=True)
                    )
                addresses.append(
                    dict(index=i, doc=doc, lang=lang, slot=side, edits=links, editions=variants)
                )
    for lang, k in [("zh", 76), ("en", 96)]:
        assert counts[lang]["articles"] == k
        counts[lang]["unique_images"] = len(drawn[lang])
    assert len(addresses) == 344
    write(folder / "addresses.json", addresses)
    return dict(
        questions=len(addresses),
        records=len(seen),
        counts=dict(counts),
        sources=dict(sources),
        calibration=overlap(key_counts),
    )


def inputs(pin):
    if not pin or sha(BOOK) != pin:
        raise ValueError("Supply the sealed images")
    card = read(BOOK)
    assert card["bindings"] == bindings()
    assert all(sha(LOCAL / k) == p for k, p in card["files"].items())
    return read(LOCAL / "addresses.json")


def main(plan):
    start = perf_counter()
    cg = cpu()
    if plan != RULE or LOCAL.exists() or BOOK.exists():
        raise ValueError("Keep the original source release")
    import cv2

    cv2.setNumThreads(1)
    release = bindings()
    _, joint = lexicon()
    roster = cases.panel.inputs(cases.data.SOURCES)
    mixed = cases.paragraphs(SURFACE)
    banks = dict(zh=Old(), en=Hands())
    print("banks", [(k, len(z.rows)) for k, z in banks.items()], flush=True)
    with TemporaryDirectory(dir=LOCAL.parent) as tmp:
        folder = Path(tmp)
        result = build(folder, banks, roster, mixed, joint)
        hashes = {p.name: sha(p) for p in folder.iterdir()}
        folder.rename(LOCAL)
    card = dict(bindings=release, **result, files=hashes, cost=receipt(cg, start))
    write(BOOK, card)
    print(sha(BOOK), result, card["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
