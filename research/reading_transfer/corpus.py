"""Seal the expanded visual reading course and all within-passage pairs.

No model restore, external generation, or use of evaluation answers. All source
addresses, glyphs and ordered passage queries stay with the local researcher.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import sys
from time import perf_counter

import numpy as np
from radial.ilm.paper import BookInput
from radial.stream_thumbnail import Thumbnail
from research.glyph_law import inputs as src
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows

from . import sources as data, overlap, archives

OUT = archives.PUBLIC / "population.json"
ROOT = archives.PRIVATE / "cohort"
ROWS = ROOT / "rows.jsonl.gz"
NAMES = (*data.PREVIOUS, *data.NEW)
FORMAT = np.dtype([(name, "<u4") for name in ("group", "start", "q", "p", "address", "count")])
FILES = ("rows.jsonl.gz", "pictures.npy", "keys", "index", "sites", "pairs.npy", "optical.npy")
SCRIPTS = (
    "research/reading_transfer/__init__.py",
    "research/reading_transfer/sources.py",
    "research/reading_transfer/corpus.py",
    "research/reading_transfer/overlap.py",
    "research/reading_transfer/archives.py",
    "research/reading_transfer/runs.cpp",
    "research/stream_held.py",
    "research/stream_exam_kit.py",
    "research/visual_reading/reserve.py",
    "research/answer_transfer/sources.py",
    "radial/stream_actions.py",
    "radial/stream_raster.py",
    "radial/stream_thumbnail.py",
    "radial/stream_thumbnail.cpp",
    "radial/ilm/language.py",
    "radial/ilm/paper.py",
)


def public():
    return dict(
        protocol=archives.RULE,
        files={k: sha(k) for k in SCRIPTS},
        original=data.old.bindings(),
        archives=archives.verify(),
        screens=overlap.pins(),
    )


def glyphs(values):
    ink = BookInput("trained")
    alphabet = ink.symbols.alphabet.spelling
    char = sorted(values)
    assert 0 < len(char) < 65536
    glyphs = [alphabet.cell(c) for c in char]
    assert all((g.width, g.height) == (32, 32) for g in glyphs)
    # Used for physical repetition. Encoded escapes are ordinary images at this boundary.
    assert len({g.rgba for g in glyphs}) == len(char)
    for j in range(0, len(char), 600):
        stream = ink.stream("".join(char[j : j + 600])).blind()
        assert [g.rgba for g in stream.visual.cells] == [g.rgba for g in glyphs[j : j + 600]]
    images = np.frombuffer(b"".join(g.rgba for g in glyphs), "u1").reshape(-1, 32, 32, 4)
    assert np.all(images[..., 3] == 255) and np.all(images[..., 0, None] == images[..., :3])
    np.save(ROOT / "pictures.npy", images[..., 0], allow_pickle=False)
    observed = []
    camera, reference = Thumbnail(compiled=True), Thumbnail(compiled=False)
    for j in range(0, len(char), 8192):
        cells = glyphs[j : j + 8192]
        out = camera(cells)
        assert np.array_equal(out, reference(cells))
        observed.append(out)
    opt = np.vstack(observed)
    np.save(ROOT / "optical.npy", opt, allow_pickle=False)
    return {ord(c): j + 1 for j, c in enumerate(char)}, dict(
        glyphs=len(char),
        escapes=sum(c not in alphabet.tiles.table for c in char),
        thumbnail_classes=len(set(map(bytes, opt))),
        physical_classes=len(char),
    )


def coverage(p, sites):
    covered = 0
    words = set()
    for x in sites:
        i, k = divmod(x, data.WIDTH)
        assert i >= 0 and i + k + 1 <= len(p)
        words.add(p[i : i + k + 1])
    for word in words:
        for at in data.placements(p, word):
            covered |= ((1 << len(word)) - 1) << at
    return covered, words


def pairable(a, b):
    # q and p are phase-independent strings of ordinal *image* keys.
    return a[1] != b[1] and not a[2] & b[2] and a[3].isdisjoint(b[3])


def compose(groups):
    """Hash-first maximal matching, without replacement, on physical passage identity."""
    matches = []
    histogram = Counter()
    for same in groups.values():
        if len(same) < 2:
            continue
        queue = sorted(same, key=lambda x: x[0])
        eligible = 0
        used = set()
        for j, a in enumerate(queue):
            for b in queue[j + 1 :]:
                if not pairable(a, b):
                    continue
                eligible += 1
                if a[-1] in used or b[-1] in used:
                    continue
                matches.append((a[-1], b[-1]))
                used.update(matches[-1])
        histogram["multi"] += 1
        histogram["eligible_passages"] += int(eligible > 0)
        histogram["eligible_edges"] += eligible
    pairs = np.array(matches, "<u4").reshape(-1, 2)
    assert len(set(pairs.flat)) == 2 * len(matches)
    return pairs, dict(histogram)


def project(pin):
    values = set()
    for r in load_rows(ROWS, pin):
        values.update(r["question"])
        values.update(r["passage"])
    by_id, inventory = glyphs(values)
    families = defaultdict(list)
    index = []
    row_lengths = []
    offset = address = 0
    with (ROOT / "keys").open("xb") as out, (ROOT / "sites").open("xb") as gold:
        for i, r in enumerate(load_rows(ROWS, pin)):
            raw_q, raw_p = r["question"], r["passage"]
            q, p = raw_q.translate(by_id), raw_p.translate(by_id)
            assert len(q) == len(raw_q) and len(p) == len(raw_p)
            raw = (q + p).encode("utf-16le", "surrogatepass")
            assert len(raw) == 2 * (len(q) + len(p)) and 0 < len(q) < len(q + p) <= data.CAPACITY
            sites = r["sites"]
            assert sites == sorted(set(sites)) and len(sites)
            area, words = coverage(p, sites)
            order = data.stamp("two-questions-v1", r["corpus"], r["ordinal"], r["source_id"])
            families[p].append((order, q, area, words, i))
            index.append((NAMES.index(r["corpus"]), offset, len(q), len(p), address, len(sites)))
            out.write(raw)
            gold.write(np.asarray(sites, "<u4").tobytes())
            offset += len(q) + len(p)
            address += len(sites)
            row_lengths.append(len(sites))
    assert offset < 2**32 and address < 2**32
    pairs, selection = compose(families)
    records = np.asarray(index, dtype=FORMAT)
    records.tofile(ROOT / "index")
    assert max(row_lengths) <= len(max(families, key=len)) * data.WIDTH
    np.save(ROOT / "pairs.npy", pairs, allow_pickle=False)
    keys = np.memmap(ROOT / "keys", "<u2", "r")
    assert len(keys) == offset and 1 <= keys.min() <= keys.max() <= len(values)
    assert all(
        np.array_equal(
            *[keys[int(r["start"] + r["q"]) : int(r["start"] + r["q"] + r["p"])] for r in records[row]]
        )
        for row in pairs
    )
    counts = np.bincount(records["group"][pairs.flatten()], minlength=len(NAMES))
    assert sum(counts) == pairs.size
    return dict(
        optical=inventory,
        rows=len(records),
        pages=len(families),
        cells=offset,
        intervals=address,
        max_intervals=max(row_lengths),
        pairs=len(pairs),
        unpaired=len(records) - pairs.size,
        **selection,
        paired_questions={k: int(n) for k, n in zip(NAMES, counts, strict=True)},
        mixed_pairs=int((records["group"][pairs[:, 0]] != records["group"][pairs[:, 1]]).sum()),
    )


def verified(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Expected external source hash")
    r = read(OUT)
    if r["binding"] != public() or r["private"] != {f: sha(ROOT / f) for f in FILES}:
        raise ValueError("Changed material or preparation")
    if not r["qualified"]:
        raise ValueError("Insufficient training sources")
    return r


def main(pin):
    t = perf_counter()
    root = src.bounds(8, False)
    if pin != archives.RULE or OUT.exists() or ROOT.exists():
        raise ValueError("Use one new preparation from the enrolled sources")
    b = public()
    screen = overlap.Screen()
    stats = screen.stats
    summary = {}
    print("reserved", stats["questions"], stats["passages"], flush=True)
    target = save_rows(ROWS, data.collect(screen, summary))
    del screen
    result = project(target)
    assert result["rows"] == sum(r["kept"] for r in summary.values())
    nn = {
        k: sum(summary[c]["kept"] for c in data.NEW if (c in data.ZH) == (k == "zh"))
        for k in ("en", "zh")
    }
    enough = min(nn.values()) >= 5000 and sum(nn.values()) >= 20000 and result["pairs"] >= 5000
    paths = {f: sha(ROOT / f) for f in FILES}
    cost = src.receipt(root, t)
    assert not cost["swap_bytes"]
    write(
        OUT,
        dict(
            binding=b,
            exclusions=stats,
            collections=summary,
            additional=nn,
            cohort=result,
            private=paths,
            qualified=enough,
            cost=cost,
        ),
    )
    print("population", sha(OUT), nn, result["pairs"], enough, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
