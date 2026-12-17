"""Whole articles with two asked-for signs and two distractors. No model access."""

from __future__ import annotations
from collections import Counter
from functools import lru_cache
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np
from research.inline_reading import sources as s
from research.evidence_geometry import requests as requests, reserve
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.glyph_law.inputs import bounds
from research.emit_stream_inline import receipt
from . import drawings as a

OUT = a.PUBLIC / "sources.json"
PIX = a.LOCAL / "pixels.zip"
X = a.LOCAL / "inputs.jsonl.gz"
Y = a.LOCAL / "placements.jsonl.gz"
SLOTS = s.SLOTS + ("\ue002", "\ue003")


def rank(doc):
    return s.h(("visual-boundaries-v1/" + doc["id"]).encode())


def screen(limit):
    _, docs = requests.inputs(a.PLAN)
    assert read(reserve.OUT)["targets"] == sha(reserve.Y)
    labels = {d["id"]: d for d in read(reserve.Y)}
    counts = Counter()
    admitted = []
    for key in reserve.NAMES[:3]:
        entries = []
        for doc in docs:
            if doc["key"] != key:
                continue
            pair = s.pair(doc, labels[doc["id"]])
            if not pair:
                continue
            opts = [
                (s.h(("distractor-v1/" + doc["id"] + "/" + str(j)).encode()), j)
                for j, c in enumerate(doc["passage"])
                if not c.isspace() and all(not a <= j < b for a, b in pair)
            ]
            if len(opts) < 2:
                continue
            counts[key] += 1
            positions = pair + [[j, j + 1] for _, j in sorted(opts)[:2]]
            entries.append((doc, positions, labels[doc["id"]]["targets"]))
        take = limit - sum(doc["key"][:2] == key[:2] for doc, *_ in admitted)
        admitted.extend(sorted(entries, key=lambda x: rank(x[0]))[:take])
    return sorted(admitted, key=lambda x: rank(x[0])), counts


def stock(ac):
    plan = read(a.LIST)
    assert sha(a.LIST) == ac["test"]
    p = {(split, no): dict(changes) for split, no, changes in a.sources()}
    for k in plan:
        g = p[k["split"], k["ordinal"]][k["position"]]
        assert list(a.identities(g)) == k["identities"]
        yield k, g


class Page(s.Typesetter):
    def __init__(self, delegate, tiles, gap):
        self.delegate = delegate
        self.language = delegate.language
        self.tiles = tiles
        self.gap = gap

    @lru_cache(maxsize=4096)
    def stamp(self, c):
        if c not in SLOTS:
            z = self.delegate.stamp(c)
            if z is None or not z.paint.size:
                return z
            # Reserve actual painted width for overhanging type. Leading and
            # trailing ink may otherwise enter a neighbouring drawing's cell.
            u, _, v, _ = s.box(z.paint)
            extra = max(0, -z.offset[0] - u)
            w = max(z.advance + extra, float(z.offset[0] + extra + v))
            if extra == 0 and w == z.advance:
                return z
            return s.Stamp(w, (z.offset[0] + extra, z.offset[1]), z.paint)
        ink = self.tiles[SLOTS.index(c)]
        n = len(ink)
        return s.Stamp(n + 2 * self.gap, (self.gap, -round(n * 0.94)), ink)


def render(doc, spans, face, tiles, gap):
    p = doc["passage"]
    assert len(tiles) == 4 and all(c not in p for c in SLOTS)
    yield "plain", face.print(p), None
    for k in sorted(range(4), key=spans.__getitem__, reverse=True):
        u, v = spans[k]
        p = p[:u] + SLOTS[k] + p[v:]
    bit = (int(rank(doc)[-1], 16) & 1) ^ int(spans[0] > spans[1])
    for turn, mode in enumerate(s.MODES[1:]):
        j = turn ^ bit
        ix = [j, 1 - j, 2, 3]
        changed, places = Page(face, [tiles[m] for m in ix], gap).print(p)
        pos = [p.index(c) for c in SLOTS]
        exterior = np.asarray(changed).copy()
        boxes = []
        for k, i in enumerate(pos):
            at = places[i]
            x, y = at.x, at.y
            patch = tiles[ix[k]]
            w = len(patch)
            assert np.array_equal(at.ink, patch)
            z = exterior[y : y + w, x : x + w]
            assert np.array_equal(255 - z, patch), (i, k, gap, w, int(np.sum(255 - z != patch)))
            if k < 2:
                z.fill(255)
            boxes.append([x, y, x + w, y + w])
        seal = s.h(exterior.tobytes())
        if turn == 0:
            fixed = (boxes, seal, changed.size)
        else:
            assert fixed == (boxes, seal, changed.size)
        yield mode, (changed, places), dict(indices=pos, tiles=ix, rectangles=boxes, outside=seal)


def renew(pin):
    assert sha(a.OUT) == pin
    book = read(a.OUT)
    assert book["protocol"] == a.RULE and book["source"] == sha(a.__file__)
    assert sha(a.PUBLIC / "protocol.md") == a.RULE and sha(a.PUBLIC / "extension.md") == a.EXT
    n = min(64, book["measures"]["extra"] // 8)
    feed = stock(book)
    roster, counts = screen(n)
    return counts, roster, feed


def placed(roster, feed):
    lang = Counter()
    for i, (doc, spans, gold) in enumerate(roster):
        group = doc["key"][:2]
        c = lang[group]
        lang[group] += 1
        size = (20, 24, 28)[c % 3]
        gap = (1, 3, 5)[(c // 3) % 3]
        refs, draws = zip(*(next(feed) for _ in range(4)))
        tiles = [a.plane(g, size) for g in draws]
        assert all(s.crop_key(z) for z in tiles) and len(set(map(s.crop_key, tiles))) == 4
        pose = dict(
            i=i,
            id=doc["id"],
            book=list(refs),
            spans=spans,
            side=size,
            gap=gap,
            tiles=list(map(a.key, tiles)),
            views={},
        )
        yield pose, doc, tiles, gold


def main(pin):
    start = perf_counter()
    root = bounds(8, False)
    if OUT.exists():
        raise FileExistsError("Bound source roster")
    counts, roster, feed = renew(pin)
    fonts = s.fonts()
    xs, ys = [], []
    unique = set()
    stamps = set()
    trimmed = set()
    temp = PIX.with_suffix(".part")
    with ZipFile(temp, "w") as pix:
        for pose, d, tiles, _ in placed(roster, feed):
            key = d["key"]
            x = dict(i=pose["i"], key=key, id=d["id"], questions=d["questions"], views={})
            stamps.update(pose["tiles"])
            trimmed.update(map(s.crop_key, tiles))
            for face in s.rr.VIEWS:
                coords, views = {}, {}
                for mode, (photo, _), note in render(
                    d, pose["spans"], fonts[key[:2], face], tiles, pose["gap"]
                ):
                    data = s.png(photo)
                    h = s.h(data)
                    if h not in unique:
                        pix.writestr(h, data)
                        unique.add(h)
                    views[mode] = h
                    if note:
                        coords[mode] = note
                assert len(set(views.values())) == 3
                x["views"][face] = views
                pose["views"][face] = coords
            xs.append(x)
            ys.append(pose)
    assert len(xs) == len({x["id"] for x in xs})
    temp.replace(PIX)
    save_rows(X, xs)
    save_rows(Y, ys)
    sizes = Counter(x["key"][:2] for x in xs)
    overview = dict(
        eligible=counts,
        selected=Counter(x["key"] for x in xs),
        total=len(xs),
        by_language=sizes,
        selected_signs=len(xs) * 4,
        distinct_stamps=len(stamps),
        distinct_crops=len(trimmed),
        qualified=min(sizes.values()) >= 32 and len(sizes) == 2,
        pictures=len(unique),
        design=Counter(f'{p["side"]}x{p["gap"]}' for p in ys),
    )
    write(
        OUT,
        dict(
            protocol=a.RULE,
            drawings=pin,
            prior=a.INLINE,
            articles=a.PLAN,
            implementation=sha(__file__),
            stats=overview,
            prompts=sha(X),
            placements=sha(Y),
            pixels=sha(PIX),
            cost=receipt(root, start),
        ),
    )
    print(overview, sha(OUT))


def inputs(pin):
    if sha(OUT) != pin:
        raise ValueError("Require signed sources")
    report = read(OUT)
    assert (
        report["implementation"] == sha(__file__)
        and report["prior"] == a.INLINE
        and sha(PIX) == report["pixels"]
    )
    assert report["drawings"] == sha(a.OUT)
    for i, x in enumerate(load_rows(X, report["prompts"])):
        assert x["i"] == i
        yield x


if __name__ == "__main__":
    main(sys.argv[1])
