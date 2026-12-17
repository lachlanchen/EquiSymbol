"""Substitute training illustrations while retaining both marked and unmarked questions."""

from collections import Counter
from contextlib import ExitStack
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from radial.stream_attention_transfer import positions
from radial.stream_pointer_vision import pairs as overlap
from research.visual_phrases import learning as base, release as reader
from research.glyph_composition import source as book, learn as composition
from research.mark_transport import course as old
from research.question_change import paths as d
from research.glyph_law.inputs import bounds
from research.stream_legend import sha, read, write
from research.emit_stream_inline import receipt
from . import mixed as m

MIXED = "d15886f2e1357d6f2a6e2e9d815ab25213ff9b9907ea4e96f860d2c59e169da5"
BOUND = "6ac8eee95583e7e9bed4046f76358b231d8cef51efc96d9eec61f7b7ff3e2bce"
FOLDER = m.HOME / "training"
OUT = m.PUBLIC / "course.json"
FILES = ("index.npy", "lengths.npy", "signs.npy", "print", "phrases", "marks", "matching", "answers")
SEED = 617360


def binding():
    m.verify(MIXED)
    meta = reader.verify(BOUND)
    p = book.verify(composition.TRAIN)
    k = read(m.a.OUT)
    d.check(m.a.FIT, k["fit"])
    assert p["pictures"]["printed"] == 23814 and p["pictures"]["distinct_48px"] == 55829
    return dict(
        protocol=m.RULE,
        panel=MIXED,
        reader=BOUND,
        base=meta["bindings"]["training"]["bound"],
        original=old.PARENT,
        archive=composition.TRAIN,
        optical=p["files"]["observation.npy"],
        drawings=k["fit"],
        corpus=d.PLAN,
        seed=SEED,
        programs={
            str(f): sha(f)
            for f in (
                m.CODE / "course.py",
                m.CODE / "mixed.py",
                "research/mark_transport/course.py",
                "radial/stream_attention_transfer.py",
                "radial/stream_pointer_vision.py",
                "equisymbol/phrase_runs.py",
                "equisymbol/phrase_runs.cpp",
                "research/visual_phrases/learning.py",
                "research/visual_phrases/release.py",
                "research/question_change/paths.py",
                "research/glyph_composition/source.py",
            )
        },
    )


def bank():
    """Raw IDs were filtered under all four established visual identity tests."""
    with np.load(m.a.FIT, allow_pickle=False) as z:
        keep = z["ids"][~z["calibration"]]
    assert len(keep) == len(np.unique(keep)) == 52324 and min(keep) >= 0 and max(keep) < 55829
    return keep


def choose(lists, page, gap, rng):
    """No replacement outside a requested role can touch a labeled alternative."""
    ranges = [[old.bounds_of(k) for k in z] for z in lists]
    if len(lists) == 2:
        selected = next((a, b) for a in ranges[0] for b in ranges[1] if b[0] >= a[1] or a[0] >= b[1])
        policy = int(rng.integers(8))
        used = (0, 1) if policy < 4 else ((policy - 4,) if policy < 6 else ())
    else:
        assert len(lists) == 1
        selected = (ranges[0][0],)
        used = (0,) if rng.integers(2) else ()
    spans = [selected[k] for k in used]
    protected = np.zeros(len(page), bool)
    for row in ranges:
        for i, j in row:
            protected[i:j] = True
    # Vary the number and length of distractors to avoid a deterministic count code.
    extras = int(rng.choice([0, 1, 2], p=[0.1, 0.3, 0.6]))
    for k in range(max(extras, int(not spans))):
        free = np.flatnonzero((~protected) & (page != gap))
        if not len(free):
            break
        i = int(rng.choice(free))
        a, b = selected[k % len(selected)]
        width = 1 if rng.integers(2) else b - a
        j = i + 1
        while j < min(len(page), i + width) and not protected[j]:
            j += 1
        while j > i + 1 and page[j - 1] == gap:
            j -= 1
        spans.append((i, j))
        protected[i:j] = True
    return used, sorted(spans)


def convert(page, spans, offset, draw):
    keep = np.ones(len(page), bool)
    for i, j in spans:
        assert 0 <= i < j <= len(page) and keep[i:j].all()
        keep[i + 1 : j] = False
    old_to_new = (np.cumsum(keep) - 1).astype("<u2")
    source = np.asarray(page[keep], dtype="<u2")
    assert int(source.max()) < offset
    keys = source.copy()
    notes = np.full((4, 3), -1, np.int16)
    if spans:
        inds = draw.choice(52324, len(spans), replace=False)
        for t, (i, j) in enumerate(spans):
            at = int(old_to_new[i])
            source[at] = int(inds[t]) + offset
            keys[at] = 0
            notes[t] = [at, i, j]
    return source, keys, notes, old_to_new


def pack_matches(keys, q):
    # A zero denotes a drawing, never the same identity as a question letter.
    ids = np.where(keys == 0, 65535, keys)
    z = overlap(ids, q)
    return np.packbits(z, axis=1, bitorder="little").view("<i2").reshape(-1)


def orders(rows, how_long, old_lengths, pairs):
    sizes = np.maximum(how_long, old_lengths)
    out = []
    for j in range(3):
        u = base.schedule(rows, pairs, sizes, j)
        out.append(dict(count=len(u), signature=base.signature(u)))
    return out


def render(folder):
    rows, labels, couples, ink, alphabet, _ = old.data()
    n = len(rows)
    linked = np.zeros(n, bool)
    linked[couples] = True
    groups = list(map(tuple, couples.tolist())) + [(i,) for i in np.flatnonzero(~linked).tolist()]
    changed = rows.copy()
    lengths = np.zeros(n, "<u2")
    sizes = np.zeros((n, 2), "<u2")
    signs = np.full((n, 4, 3), -1, "<i2")
    offset = len(np.load(old.geo.BANK, mmap_mode="r", allow_pickle=False))
    assert 0 < offset < 65536 - 52324
    generator, pictures = (
        np.random.Generator(np.random.PCG64(s)) for s in np.random.SeedSequence(SEED).spawn(2)
    )
    totals = Counter()
    histogram = Counter()
    patterns = Counter()
    # Index order stays fixed. The underlying cells and marks follow complete groups.
    first = addr = 0
    with ExitStack() as f:
        blocks = {
            name: f.enter_context((folder / name).open("xb", buffering=2**20))
            for name in FILES
            if not name.endswith(".npy") and name != "phrases"
        }
        words = np.memmap(folder / "phrases", dtype="<u2", mode="w+", shape=(n, base.WIDTH))
        # Store phrase rows at original training indices. Keep flat optical arrays contiguous.
        keys = []
        indices = []

        def commit():
            fields = np.concatenate(keys)
            runs = alphabet.group(fields, sizes[indices])
            words[indices] = runs.words
            lengths[indices] = runs.lengths
            assert np.all((runs.owners[fields == 0] >> 13) == 1)
            runs.owners.tofile(blocks["marks"])
            keys.clear()
            indices.clear()

        for ids in groups:
            qlist = []
            gold = []
            page = None
            for i in ids:
                _, ptr, q, z, b, k = map(int, rows[i])
                qlist.append(ink[ptr : ptr + q])
                view = ink[ptr + q : ptr + q + z]
                if page is not None:
                    assert np.array_equal(page, view)
                page = view
                gold.append(labels[b : b + k])
            active, edits = choose(gold, page, alphabet.gap, generator)
            original, tape, trace, projection = convert(page, edits, offset, pictures)
            histogram[
                f"{len(ids)} questions / {len(active)} roles / {len(edits)-len(active)} others"
            ] += 1
            totals["paired_groups" if len(ids) == 2 else "single_groups"] += 1
            totals["edited_roles"] += len(active)
            totals["distractors"] += len(edits) - len(active)
            totals["no_insertion"] += int(not edits)
            updated = []
            for j, i in enumerate(ids):
                q = qlist[j]
                target = old.carry(gold[j], projection)
                updated.append(set(target.tolist()))
                patterns[str(d.NAMES[int(rows[i]["group"])])] += 1
                changed[i] = (rows[i]["group"], first, len(q), len(tape), addr, len(target))
                signs[i] = trace
                sizes[i] = len(q), len(tape)
                placed = np.concatenate((q, tape))
                observed = np.concatenate((q, original))
                assert placed.dtype == observed.dtype == np.uint16
                addresses = pack_matches(placed, len(q))
                assert len(addresses) == len(placed)
                if i % 997 == 0:
                    check = positions(np.where(placed == 0, 65535, placed), len(q))[:, 8:]
                    test = np.unpackbits(addresses.view("u1").reshape(-1, 2), axis=1, bitorder="little")[
                        :, :10
                    ]
                    assert np.array_equal(255 * test, check)
                keys.append(placed)
                indices.append(i)
                blocks["print"].write(observed.tobytes())
                blocks["matching"].write(addresses.tobytes())
                blocks["answers"].write(target.tobytes())
                first += len(placed)
                addr += len(target)
                totals["requests"] += 1
                totals["drawing_presentations"] += len(edits)
                totals["merged_alternatives"] += len(gold[j]) - len(target)
            if len(ids) == 2:
                assert updated[0].isdisjoint(updated[1])
            if len(indices) >= 4096:
                commit()
                if totals["requests"] % 32768 <= 1:
                    print("encoded", totals["requests"], first, flush=True)
        if indices:
            commit()
        words.flush()
    assert np.array_equal(sizes[:, 0], rows["q"]) and np.array_equal(sizes[:, 1], changed["p"])
    assert n == d.COUNT == totals["requests"] and lengths.min() >= 6
    assert totals["paired_groups"] == d.PAIRS and first == int(sizes.sum())
    assert addr == int(changed["count"].sum())
    for key in ("marks", "matching", "print"):
        assert (folder / key).stat().st_size == first * 2
    np.save(folder / "index.npy", changed)
    np.save(folder / "lengths.npy", lengths)
    np.save(folder / "signs.npy", signs)
    prior = np.load(base.p.PRIVATE / "lengths.npy", allow_pickle=False)
    return dict(
        entries=offset,
        counts=totals,
        cells=first,
        sites=addr,
        words=int(lengths.sum()),
        groups=histogram,
        corpora=patterns,
        passes=orders(rows, lengths, prior, couples),
        pictures=len(bank()),
    )


def verify(pin):
    x = d.read(OUT, pin)
    assert x["bindings"] == binding()
    for name in FILES:
        d.check(FOLDER / name, x["files"][name])
    return x


def build(pin):
    root = bounds(8, False)
    tick = perf_counter()
    assert not FOLDER.exists() and not OUT.exists() and pin == MIXED
    b = binding()
    with TemporaryDirectory(dir=m.HOME) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        summary = render(folder)
        digests = {f: sha(folder / f) for f in FILES}
        folder.rename(FOLDER)
    write(OUT, dict(bindings=b, summary=summary, files=digests, cost=receipt(root, tick)))
    print("training examples", summary["counts"], sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    build(*sys.argv[1:])
