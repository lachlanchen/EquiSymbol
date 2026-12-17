"""Cross answer and decoy placements while holding the drawing count fixed."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np

from research.visual_roles import course as source
from research.mark_transport import course as old
from research.visual_phrases import learning as base
from research.question_change import paths as d
from research.glyph_law.inputs import bounds
from research.stream_legend import sha, write
from research.emit_stream_inline import receipt
from . import panel as m

MIXED = "67aebec472b5d343bdab70b2a27b80185a6813bac5866ae116b218b542a1fc81"
FOLDER = m.HOME / "training"
OUT = m.PUBLIC / "course.json"
FILES = source.FILES + ("parent.npy",)
SEED = 617700
PARENT = source.m.HOME / "predict" / "adapter.safetensors"
WEIGHTS = "85ba1f257e0efc780ae1ac376d0b9584c48bddbf85a054a7f75d24476a877060"
PREVIOUS = "ba5ddf5ac0c4d87f30b0a43767b349ca2757c31b00a2c742d65af45cb9820634"
ROLES = ((False, False), (False, True), (True, False), (True, True))


def binding():
    m.verify(MIXED)
    previous = source.binding()
    d.check(PARENT, WEIGHTS)
    assert d.read(source.m.PUBLIC / "predict.json", PREVIOUS)["weights"] == WEIGHTS
    return dict(
        protocol=m.RULE,
        panel=MIXED,
        previous=previous,
        base=previous["base"],
        weights=WEIGHTS,
        trained=PREVIOUS,
        programs={str(k): sha(k) for k in (m.CODE / "course.py", m.CODE / "panel.py")},
        seed=SEED,
        learning=dict(
            steps="two full passes",
            rate=0.0001,
            warmup=0.05,
            decay=0.01,
            beta=[0.90, 0.98],
            floor=0.05,
            clip=1.0,
            pair_weight=0.25,
            temperature=2.0,
            transfer=0.5,
            worst=0.5,
        ),
    )


def select(gold, page, gap, rng):
    left, right = ([old.bounds_of(k) for k in z] for z in gold)
    pair = next(((a, b) for a in left for b in right if a[1] <= b[0] or b[1] <= a[0]), None)
    if pair is None:
        return "overlap"
    available = page != gap
    for a, b in left + right:
        available[a:b] = False
    other = np.flatnonzero(available)
    if len(other) < 2:
        return "short"
    decoys = rng.choice(other, 2, replace=False)
    return pair, tuple((int(i), int(i) + 1) for i in decoys)


class Fixed:
    def __init__(self, indices):
        self.indices = indices

    def choice(self, limit, count, replace):
        assert (
            not replace
            and count == 2
            and len(set(self.indices)) == 2
            and 0 <= min(self.indices) <= max(self.indices) < limit
        )
        return self.indices


def versions(page, pair, decoys, offset, drawings):
    """Keep the same observation for each role regardless of left to right order."""
    for active in ROLES:
        spans = [(pair if active[k] else decoys)[k] for k in range(2)]
        order = sorted(range(2), key=spans.__getitem__)
        projected = source.convert(
            page, [spans[k] for k in order], offset, Fixed([drawings[k] for k in order])
        )
        original, tape, trace, projection = projected
        for k, (a, b) in enumerate(pair):
            z = original[projection[a] : int(projection[b - 1]) + 1]
            index = int(projection[spans[k][0]])
            assert original[index] == offset + int(drawings[k])
            if active[k]:
                assert len(z) == 1 and z[0] == original[index]
            else:
                assert np.array_equal(z, page[a:b])
        yield active, original, tape, trace, projection


def order(rows, lengths, clean, clean_lengths, epoch):
    if len(rows) % 8:
        raise ValueError("Partial article")
    width = clean["q"] + clean["p"]
    tokens = np.maximum(lengths, clean_lengths)
    labels = np.maximum(rows["count"], clean["count"])
    if not (
        2 <= width.min() <= width.max() <= 960
        and 6 <= tokens.min() <= tokens.max() <= base.WIDTH
        and labels.min() >= 1
    ):
        raise ValueError("Unknown geometry")
    groups = defaultdict(list)
    for i, (w, t) in enumerate(
        zip(width.reshape(-1, 8).max(1), tokens.reshape(-1, 8).max(1), strict=True)
    ):
        groups[
            (min(960, 128 * ((int(w) + 127) // 128)), min(base.WIDTH, 64 * ((int(t) + 63) // 64)))
        ].append(i)
    rng = np.random.Generator(np.random.PCG64(SEED + 10 + epoch))
    plan = []
    for (width, tokens), articles in sorted(groups.items()):
        size = min(base.BATCH, base.RUN_LIMIT // tokens) // 8
        assert size >= 1
        rng.shuffle(articles)
        for k in range(0, len(articles), size):
            ids = tuple(j for a in articles[k : k + size] for j in range(8 * a, 8 * a + 8))
            plan.append(base.Pack(ids, len(ids) // 2, width, tokens, max(int(labels[j]) for j in ids)))
    rng.shuffle(plan)
    assert np.array_equal(
        np.sort(np.fromiter((v for batch in plan for v in batch.ids), np.int64)), np.arange(len(rows))
    )
    return plan


def render(folder):
    rows, labels, couples, ink, alphabet, _ = old.data()
    assert len(couples) == d.PAIRS == 45842
    n = 8 * len(couples)
    changed = np.empty(n, dtype=rows.dtype)
    parents = np.empty(n, dtype="<u4")
    lengths = np.zeros(n, "<u2")
    sizes = np.zeros((n, 2), "<u2")
    signs = np.full((n, 4, 3), -1, "<i2")
    offset = len(np.load(old.geo.BANK, mmap_mode="r", allow_pickle=False))
    assert 0 < offset < 65536 - 52324
    generator, pictures = (
        np.random.Generator(np.random.PCG64(s)) for s in np.random.SeedSequence(SEED).spawn(2)
    )
    totals = Counter()
    patterns = Counter()
    skip = Counter()
    first = addr = cursor = 0
    seen = np.zeros(52324, bool)
    with ExitStack() as f:
        blocks = {
            name: f.enter_context((folder / name).open("xb", buffering=2**20))
            for name in FILES
            if not name.endswith(".npy") and name != "phrases"
        }
        words = np.memmap(folder / "phrases", dtype="<u2", mode="w+", shape=(n, base.WIDTH))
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

        for ids in couples.tolist():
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
            draw = select(gold, page, alphabet.gap, generator)
            if isinstance(draw, str):
                skip[draw] += 1
                continue
            selected, extra = draw
            drawings = pictures.choice(52324, 2, replace=False)
            seen[drawings] = True
            assert rows[ids[0]]["group"] == rows[ids[1]]["group"]
            totals["articles"] += 1
            for active, original, tape, trace, projection in versions(
                page, selected, extra, offset, drawings
            ):
                updated = []
                for j, i in enumerate(ids):
                    q = qlist[j]
                    target = old.carry(gold[j], projection)
                    updated.append(set(target.tolist()))
                    a, b = selected[j]
                    assert (
                        d.SPAN * int(projection[a]) + int(projection[b - 1]) - int(projection[a])
                        in updated[-1]
                    )
                    patterns[d.NAMES[int(rows[i]["group"])]] += 1
                    changed[cursor] = (rows[i]["group"], first, len(q), len(tape), addr, len(target))
                    signs[cursor] = trace
                    parents[cursor] = i
                    sizes[cursor] = len(q), len(tape)
                    placed = np.concatenate((q, tape))
                    observed = np.concatenate((q, original))
                    assert placed.dtype == observed.dtype == np.uint16
                    addresses = source.pack_matches(placed, len(q))
                    assert len(addresses) == len(placed)
                    keys.append(placed)
                    indices.append(cursor)
                    blocks["print"].write(observed.tobytes())
                    blocks["matching"].write(addresses.tobytes())
                    blocks["answers"].write(target.tobytes())
                    first += len(placed)
                    addr += len(target)
                    totals["requests"] += 1
                    totals["drawing_presentations"] += 2
                    totals["drawing_answers" if active[j] else "word_answers"] += 1
                    totals["merged_alternatives"] += len(gold[j]) - len(target)
                    cursor += 1
                assert updated[0].isdisjoint(updated[1])
                totals["disjoint_pairs"] += 1
            if len(indices) >= 4096:
                commit()
                if cursor % 32768 == 0:
                    print("encoded", cursor, first, flush=True)
        if indices:
            commit()
        words.flush()
        words = None
    n = cursor
    with (folder / "phrases").open("r+b") as file:
        file.truncate(n * base.WIDTH * 2)
    lengths, sizes, signs, changed, parents = lengths[:n], sizes[:n], signs[:n], changed[:n], parents[:n]
    assert (
        n
        == 8 * totals["articles"]
        == 2 * totals["drawing_answers"]
        == 2 * totals["word_answers"]
        == totals["requests"]
        == totals["disjoint_pairs"] * 2
    )
    assert totals["articles"] + sum(skip.values()) == d.PAIRS
    clean = rows[parents]
    assert np.array_equal(sizes[:, 0], clean["q"]) and np.array_equal(sizes[:, 1], changed["p"])
    assert (
        n > 0
        and lengths.min() >= 6
        and first == int(sizes.sum())
        and addr == int(changed["count"].sum())
    )
    for key in ("marks", "matching", "print"):
        assert (folder / key).stat().st_size == first * 2
    for key, value in zip(FILES[:3] + ("parent.npy",), (changed, lengths, signs, parents), strict=True):
        np.save(folder / key, value)
    prior = np.load(base.p.PRIVATE / "lengths.npy", allow_pickle=False)[parents]
    passes = []
    for epoch in range(2):
        plan = order(changed, lengths, clean, prior, epoch)
        passes.append(dict(count=len(plan), signature=base.signature(plan)))
    return dict(
        entries=offset,
        counts=totals,
        skip=skip,
        cells=first,
        sites=addr,
        words=int(lengths.sum()),
        corpora=patterns,
        passes=passes,
        pictures=int(seen.sum()),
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
