"""Recompose training streams while keeping an explicit old-to-new map per mark."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from equisymbol.phrase_runs import Lexicon
from radial.stream_attention_transfer import positions, SIDE
from research.glyph_law.inputs import bounds
from research.emit_stream_inline import receipt
from research.question_change import paths as d
from research.reading_transfer import geometry as geo
from research.stream_legend import read, sha
from research.visual_phrases import prepare as p

SEED = 617264
RULE = "eb37ad10b2cdb964a0c2e86b2c4d955d5db7ac4b58ac240b165a1294ec6a65b8"
PARENT = "ccd38354a63172a751a92ea16569ee51d82ba139c0933082bfdd6b275dfaf642"
PUBLIC = Path("evidence/stream-v1/mark-transport/")
LOCAL = Path(".local/stream-v1/mark-transport/")
OUT = PUBLIC / "course.json"
HOME = LOCAL / "views"
INDEX = [(k, "<i8") for k in ("original", "sample", "start", "p", "address", "count", "changed")]
FILES = ("ink", "map", "layout", "words", "owners", "spans", "index.npy", "lengths.npy")


def streams():
    return tuple(np.random.Generator(np.random.PCG64(s)) for s in np.random.SeedSequence(SEED).spawn(3))


def binding():
    d.check(PUBLIC / "protocol.md", RULE)
    return dict(
        rule=RULE,
        initial=PARENT,
        corpus=d.PLAN,
        code={
            str(f): sha(f)
            for f in (
                Path("research/mark_transport/course.py"),
                "radial/stream_attention_transfer.py",
                "radial/stream_pointer_vision.py",
                "equisymbol/phrase_runs.py",
                "equisymbol/phrase_runs.cpp",
                "research/visual_phrases/prepare.py",
                "research/question_change/paths.py",
            )
        },
    )


def bounds_of(k):
    first, offset = divmod(int(k), d.SPAN)
    return first, first + offset + 1


def carry(codes, index):
    """Map the two ends separately. Distinct answers can have equal images."""
    output = []
    for value in codes:
        a, b = bounds_of(value)
        i, j = int(index[a]), int(index[b - 1])
        assert 0 <= j - i < b - a <= d.SPAN
        destination = d.SPAN * i + (j - i)
        if destination not in output:
            output.append(destination)
    return np.asarray(output, "<i4")


def regions(page, gap, targets, rng):
    intervals = [[bounds_of(k) for k in answers] for answers in targets]
    for x, y in product(*intervals):
        if x[0] >= y[1] or y[0] >= x[1]:
            break
    else:
        return []
    selected = [x, y]
    blocked = np.zeros(len(page), bool)
    for ranges in intervals:
        for a, b in ranges:
            blocked[a:b] = True
    for a, b in (x, y):
        # Use the answer length if possible and stop at an obstacle. Never collapse an alternative gold span inside a distractor.
        starts = np.flatnonzero((~blocked) & (page != gap))
        if not len(starts):
            continue
        i = int(rng.choice(starts))
        j = i + 1
        while j < min(i + b - a, len(page)) and not blocked[j]:
            j += 1
        while j > i + 1 and page[j - 1] == gap:
            j -= 1
        selected.append((i, j))
        blocked[i:j] = True
    return selected


def substitute(page, spans, alphabet, rng):
    """Create a monotone quotient. Never store a flag on student features."""
    if not spans:
        return page, page, np.arange(len(page), dtype="<u2")
    chosen = []
    # Require distinct symbols absent from this page, even on single-site edits.
    while len(chosen) < len(spans):
        g = int(rng.choice(alphabet))
        if g not in chosen and not np.any(page == g):
            chosen.append(g)
    retained = np.ones(len(page), bool)
    for i, j in spans:
        assert retained[i:j].all() and 0 <= i < j <= len(page)
        retained[i + 1 : j] = False
    address = (np.cumsum(retained, dtype=np.int32) - 1).astype("<u2")
    ink = page[retained]
    keys = ink.copy()
    hidden = rng.random(len(spans)) < 0.5
    for ordinal, ((i, j), mark) in enumerate(zip(spans, chosen, strict=True)):
        ink[address[i]] = mark
        keys[address[i]] = 0 if hidden[ordinal] else mark
    assert address[0] == 0 and address[-1] + 1 == len(ink)
    return ink, keys, address


def data():
    book, index, labels, pairs = d.raw()
    p.verify(PARENT)
    d.check(geo.BANK, book["bank"])
    source = d.read(d.POPULATION, book["bindings"]["population"])
    d.check(d.COURSE / "keys", source["private"]["keys"])
    keys = np.memmap(d.COURSE / "keys", "<u2", "r")
    glyphs = read(p.PRIVATE / "lexicon.json")
    alphabet = Lexicon(glyphs["keys"], glyphs["scores"])
    bank = np.load(geo.BANK, allow_pickle=False)
    usable = np.flatnonzero(bank[:, 128:].max(-1) > bank[:, 128:].min(-1))
    assert len(usable) == 11189 and alphabet.gap not in usable and 0 not in usable
    return index, labels, pairs, keys, alphabet, usable


def build(where):
    index, labels, pairs, ink, alphabet, usable = data()
    draw, pictures, _ = streams()
    n = 2 * len(pairs)
    changed = np.zeros(n, INDEX)
    lengths = np.zeros(n, dtype="<i4")
    sizes = np.zeros((n, 2), dtype="<i4")
    counts = Counter()
    with ExitStack() as stack:
        files = {
            name: stack.enter_context((where / name).open("xb")) for name in FILES if "." not in name
        }
        keylist = []

        def project(i, end):
            addresses = sizes[i:end]
            keys = np.concatenate(keylist)
            mapped = alphabet.group(keys, addresses)
            assert len(mapped.owners) == len(keys) and int(mapped.lengths.min()) >= 6
            lengths[i:end] = mapped.lengths
            mapped.words.tofile(files["words"])
            mapped.owners.tofile(files["owners"])
            keylist.clear()

        start = addr = original = chunk = 0
        for j, ids in enumerate(pairs):
            rows = index[ids]
            queries = []
            pages = []
            gold = []
            for row in rows:
                _, offset, q, length, answer, num = map(int, row)
                queries.append(ink[offset : offset + q])
                pages.append(ink[offset + q : offset + q + length])
                gold.append(labels[answer : answer + num])
            assert np.array_equal(*pages) and rows[0]["group"] == rows[1]["group"]
            edits = regions(pages[0], alphabet.gap, gold, draw)
            pixels, observed, pi = substitute(pages[0], edits, usable, pictures)
            counts["pairs"] += 1
            counts["changed_pairs"] += int(bool(edits))
            counts["distractors"] += max(len(edits) - 2, 0)
            counts["symbols"] += len(edits)
            counts["without_key"] += int((observed == 0).sum())
            counts["old_page"] += len(pages[0])
            counts["new_page"] += len(pixels)
            taken = []
            for k, question in enumerate(queries):
                i = j * 2 + k
                target = carry(gold[k], pi)
                taken.append(target)
                counts["merged_targets"] += len(gold[k]) - len(target)
                counts["targets"] += len(target)
                q = len(question)
                rendered = np.concatenate((question, pixels))
                lookup = np.concatenate((question, observed))
                # A zero (withheld dictionary key) never matches a known question mark.
                plane = positions(np.where(lookup > 0, lookup, 65535), q)
                assert plane.shape == (q + len(pixels), SIDE) and plane.dtype == np.uint8
                full = np.concatenate((np.arange(q, dtype="<u2"), q + pi))
                assert full[0] == 0 and full[-1] == len(rendered) - 1 and np.diff(full).max() <= 1
                assert full.dtype == lookup.dtype == rendered.dtype == np.uint16
                changed[i] = (
                    int(ids[k]),
                    original,
                    start,
                    len(pixels),
                    addr,
                    len(target),
                    int(bool(edits)),
                )
                sizes[i] = [q, len(pixels)]
                original += len(full)
                start += len(rendered)
                addr += len(target)
                keylist.append(lookup)
                for name, values in (
                    ("ink", rendered),
                    ("map", full),
                    ("layout", plane),
                    ("spans", target),
                ):
                    files[name].write(values.tobytes())
            counts["targets_shared_after"] += int(bool(set(taken[0]) & set(taken[1])))
            if j % 2048 == 2047 or j == len(pairs) - 1:
                base = 2 * j + 2
                project(chunk, base)
                chunk = base
                if base % 16384 == 0:
                    print("transformed", base, flush=True)
    np.save(where / "index.npy", changed, allow_pickle=False)
    np.save(where / "lengths.npy", lengths, allow_pickle=False)
    assert original == int((index["q"] + index["p"])[pairs.ravel()].sum())
    assert start == sizes.sum() and addr == counts["targets"]
    counts.update(dict(questions=n, cells=start, old_cells=original, runs=int(lengths.sum())))
    return dict(
        counts=counts,
        corpora={d.NAMES[int(k)]: int(v) for k, v in Counter(index["group"][pairs[:, 0]]).items()},
    )


def verify(pin):
    card = d.read(OUT, pin)
    assert card["bindings"] == binding()
    for key in FILES:
        d.check(HOME / key, card["assets"][key])
    return card


def main(pin):
    t = perf_counter()
    root = bounds(8, False)
    assert pin == RULE and not HOME.exists() and not OUT.exists()
    b = binding()
    LOCAL.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=LOCAL) as tmp:
        dest = Path(tmp) / "view"
        dest.mkdir()
        data = build(dest)
        signatures = {f: sha(dest / f) for f in FILES}
        dest.rename(HOME)
    d.save(OUT, dict(bindings=b, **data, assets=signatures, cost=receipt(root, t)))
    print(data, sha(OUT), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
