"""Place two unnamed book drawings in an ordinary printed paragraph, without inference."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import sys

from PIL import Image
import numpy as np

from equisymbol.visual_cache import references
from research.answer_transfer.printer import Stamp, Typesetter
from research.reading_confirmation import exposure
from research.glyph_law.inputs import bounds
from research.emit_stream_inline import receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.glyph_composition import new_pages as new
from research.enroll_ilm_singles import unpack
from radial.stream_selection_base import lexicon
from research.reading_confirmation import reserve as rr

SRC = "8b6144bcec7497bf3991acacc1505ba46395afe47bf13a6acd672a90e393fc5f"
CONF = "0d355be4fb1de43132ba1b929b3d9ec0bc5ab9e5b74eb3f0d838669d6489c759"
SCREEN = "0d24866d7a592469d5dd23f36bf7fff44577b7724f8ed7709ed368d7be7ff3a3"
RULE = "9500780c4bc613102cd0e9da2d190a930382bb51a73b9b9426def208564b4688"
DETAIL = "1a8f22253538467078042a06be924181186e45af2f6de35b8ce72afb4a1d217c"
PUBLIC = Path("evidence/stream-v1/inline-reading/")
LOCAL = Path(".local/stream-v1/inline-reading/")
OUT = PUBLIC / "sources.json"
X = LOCAL / "inputs.jsonl.gz"
Y = LOCAL / "placements.jsonl.gz"
PICS = LOCAL / "pixels.zip"
SLOTS = ("\ue000", "\ue001")
MODES = ("plain", "first", "second")
LANGS = ("en", "zh")


def h(b):
    return sha256(b).hexdigest()


def rank(doc):
    return h(("inline-page-v1/" + doc["id"]).encode())


def pair(doc, label):
    assert (label["key"], label["id"]) == (doc["key"], doc["id"])
    p = doc["passage"]
    t = rr.norm(p)
    qs = list(map(rr.norm, doc["questions"]))
    for (a, b), (c, d) in product(*label["targets"]):
        assert 0 <= a < b <= len(p) and 0 <= c < d <= len(p)
        if b > c and d > a:
            continue
        u, v = rr.norm(p[a:b]), rr.norm(p[c:d])
        if not u or not v or u == v:
            continue
        if all(0 <= t.find(w) == t.rfind(w) and all(w not in q for q in qs) for w in (u, v)):
            return [[a, b], [c, d]]


def enroll():
    docs = exposure.verify(SCREEN, CONF)
    assert len(docs) == 256 and read(rr.OUT)["targets"] == sha(rr.Y)
    labels = {d["id"]: d for d in read(rr.Y)}
    hits = {d["id"]: p for d in docs if (p := pair(d, labels[d["id"]]))}
    chosen = []
    counts = {}
    for lang in LANGS:
        pool = sorted((d for d in docs if d["key"].startswith(lang) and d["id"] in hits), key=rank)
        left = []
        picked = []
        for key in rr.NAMES:
            if key[:2] != lang:
                continue
            candidates = [d for d in pool if d["key"] == key]
            counts[key] = len(candidates)
            picked.extend(candidates[:32])
            left.extend(candidates[32:])
        chosen.extend(picked + sorted(left, key=rank)[: 64 - len(picked)])
    assert len({q["id"] for q in chosen}) == len(chosen)
    return [(d, hits[d["id"]]) for d in sorted(chosen, key=rank)], counts


def box(pic):
    """The tight support of an ink array, in the coordinates of that array."""
    y, x = np.nonzero(pic)
    return (int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)) if len(y) else None


def crop_key(pic):
    bounds_ = box(pic)
    if bounds_ is None:
        return None
    left, top, end, bottom = bounds_
    return h(bytes([end - left, bottom - top]) + pic[top:bottom, left:end].tobytes())


def stamp(g):
    return 255 - np.asarray(g.visual(24).convert("L"))


def alphabet():
    shapes, short = set(), set()
    refs = references()
    assert len(refs) == 28534
    for g in refs:
        z = stamp(g)
        shapes.add(h(z.tobytes()))
        short.add(crop_key(z))
    return shapes, short


def drawings(counts):
    joint = lexicon()[1]
    for entry in new.requests(SRC):
        sheets = [
            unpack(joint, entry["pages"][k]["wire"], entry["pages"][k]["page"]) for k in new.SHEETS
        ]
        a, b = (f.cells for f in sheets)
        assert len(a) == len(b)
        changes = [i for i, (u, v) in enumerate(zip(a, b)) if u.digest != v.digest]
        assert len(changes) >= 2 and all(
            b[i].digest == a[j].digest for i, j in zip(changes, changes[1:] + changes[:1])
        )
        counts["portfolios"] += 1
        pics = [a[changes[0]], b[changes[0]]]
        tiles = [stamp(g) for g in pics]
        if not all(t.any() for t in tiles):
            counts["blank"] += 1
        elif np.array_equal(*tiles) or crop_key(tiles[0]) == crop_key(tiles[1]):
            counts["same"] += 1
        else:
            yield (
                dict(split=entry["split"], ordinal=entry["ordinal"], original=[g.digest for g in pics]),
                tiles,
            )


class WithDrawings(Typesetter):
    def __init__(self, font, tiles):
        self.language = font.language
        self.delegate = font
        self.tiles = tiles

    def stamp(self, c):
        if c in SLOTS:
            return Stamp(28, (2, -23), self.tiles[SLOTS.index(c)])
        return self.delegate.stamp(c)


def sheets(doc, spans, face, tiles):
    p = doc["passage"]
    assert all(c not in p for c in SLOTS)
    yield "plain", face.print(p), None
    substitution = p
    order = sorted(range(2), key=spans.__getitem__)
    for k in order[::-1]:
        a, b = spans[k]
        substitution = substitution[:a] + SLOTS[k] + substitution[b:]
    bit = int(rank(doc)[-1], 16) & 1
    for v, mode in enumerate(MODES[1:]):
        ix = [order.index(i) ^ bit ^ v for i in range(2)]
        changed, places = WithDrawings(face, [tiles[j] for j in ix]).print(substitution)
        pos = [substitution.index(c) for c in SLOTS]
        left_over = np.asarray(changed).copy()
        rects = []
        for j, i in enumerate(pos):
            ctr = places[i]
            x, y = ctr.x, ctr.y
            z = left_over[y : y + 24, x : x + 24]
            assert np.array_equal(255 - z, tiles[ix[j]])
            z.fill(255)
            rects.append([x, y, x + 24, y + 24])
        exterior = h(left_over.tobytes())
        if not v:
            fixed = (rects, exterior, changed.size)
        else:
            assert fixed == (rects, exterior, changed.size)
        yield mode, (changed, places), dict(indices=pos, tiles=ix, rectangles=rects, outside=exterior)


def png(im):
    buf = BytesIO()
    im.save(buf, format="PNG", compress_level=2)
    blob = buf.getvalue()
    with Image.open(BytesIO(blob)) as decoded:
        assert decoded.mode == "L" and not decoded.info and decoded.tobytes() == im.tobytes()
    return blob


def bindings():
    assert sha(PUBLIC / "protocol.md") == RULE and sha(PUBLIC / "sources.md") == DETAIL
    assert sha(rr.OUT) == CONF and sha(exposure.PUBLIC) == SCREEN and sha(new.BOOK) == SRC
    return dict(
        protocol=RULE,
        sign_order=DETAIL,
        sources=CONF,
        exposure=SCREEN,
        drawings=SRC,
        implementation={
            f: sha(f)
            for f in (
                "research/inline_reading/sources.py",
                "research/reading_confirmation/reserve.py",
                "research/answer_transfer/printer.py",
                "research/glyph_composition/new_pages.py",
                "equisymbol/visual_cache.py",
                "research/enroll_ilm_singles.py",
                "radial/stream_folio.py",
            )
        },
    )


def fonts():
    return {(lang, v): rr.printer(lang, v) for lang in LANGS for v in rr.VIEWS}


def main(pin):
    t = perf_counter()
    root = bounds(8, False)
    bind = bindings()
    if pin != RULE or OUT.exists():
        raise ValueError("Use the original protocol before evaluating")
    docs, eligible = enroll()
    types = fonts()
    shapes, short = alphabet()
    counts = Counter()
    xs, ys = [], []
    cells = set()
    signs = set()
    unique = set()
    audit = Counter()
    LOCAL.mkdir(parents=True, exist_ok=True)
    temp = LOCAL / "rendering.zip"
    with ZipFile(temp, "w") as archive:
        for i, ((d, spans), (ref, tiles)) in enumerate(zip(docs, drawings(counts))):
            key = d["key"]
            by_view = {}
            coords = {}
            for tile in tiles:
                dig = h(tile.tobytes())
                crop = crop_key(tile)
                audit["tile_hits"] += dig in shapes
                audit["crop_hits"] += crop in short
                signs.add(dig)
            cells.update(ref["original"])
            for view in rr.VIEWS:
                hashes, arrangement = {}, {}
                for name, (image, _), record in sheets(d, spans, types[key[:2], view], tiles):
                    b = png(image)
                    k = h(b)
                    if k not in unique:
                        archive.writestr(k, b)
                        unique.add(k)
                    hashes[name] = k
                    if record is not None:
                        arrangement[name] = record
                assert len(set(hashes.values())) == 3
                by_view[view] = hashes
                coords[view] = arrangement
            xs.append(dict(i=i, key=key, id=d["id"], questions=d["questions"], views=by_view))
            ys.append(
                dict(
                    i=i,
                    id=d["id"],
                    spans=spans,
                    book=ref,
                    tiles=[h(t.tobytes()) for t in tiles],
                    views=coords,
                )
            )
            if (i + 1) % 32 == 0:
                print(i + 1, round(perf_counter() - t, 2), flush=True)
    assert not PICS.exists()
    temp.rename(PICS)
    save_rows(X, xs)
    save_rows(Y, ys)
    collections = Counter(r["key"] for r in xs)
    sizes = Counter(r["key"][:2] for r in xs)
    report = dict(
        bindings=bind,
        eligible=eligible,
        selected=collections,
        by_language=sizes,
        qualified=all(sizes[l] >= 32 for l in LANGS),
        drawing_pairs=counts,
        original_signs=len(cells),
        rendered_signs=len(signs),
        alphabet_matches=audit,
        views=len(xs) * 6,
        distinct=len(unique),
        prompts=sha(X),
        placements=sha(Y),
        pixels=sha(PICS),
        wall=receipt(root, t),
    )
    write(OUT, report)
    print(
        sha(OUT),
        {k: v for k, v in report.items() if k not in ("bindings", "prompts", "placements", "pixels")},
    )


def inputs(pin):
    if sha(OUT) != pin:
        raise ValueError("Require the external source digest")
    doc = read(OUT)
    assert doc["bindings"] == bindings() and sha(PICS) == doc["pixels"]
    for i, s in enumerate(load_rows(X, doc["prompts"])):
        assert s["i"] == i
        yield s


if __name__ == "__main__":
    main(sys.argv[1])
