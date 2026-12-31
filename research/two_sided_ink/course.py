"""Project genuine training windows. Query and page ink can veto a window only."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np

from equisymbol import visual_grid as grid, handwriting_page
from research.reading_chain import emit as old
from research.story_layout import reserve as story
from . import study as s
from .study import c

BANK = Path.home() / ".cache/equisymbol/surprising-ink/training"
GROUPS = ("wikipedia-zh", "minimind")
ATLAS = "atlas.npz"
WINDOWS = "course.u16"
COUNTS = "adjacent.npz"
SCHEDULE = "schedule.npy"
SITES = 64
VETO = 12


def windows(rows):
    return np.lib.stride_tricks.sliding_window_view(rows, VETO, axis=-1)


class Screen:
    """Cheap necessary condition followed by an exact twelve-cell equality check."""

    bits = (1 << 24) - 1
    weights = (
        np.random.default_rng(s.SEED).integers(1, 1 << 31, VETO, dtype=np.uint32) | 1
    )

    def __init__(self, sequences):
        self.lookup = np.zeros(self.bits + 1, bool)
        self.grams = set()
        for x in sequences:
            v = np.asarray(x, "<u2")
            if len(v) < VETO:
                continue
            view = windows(v)
            self.lookup[self.bucket(view)] = True
            self.grams.update(row.tobytes() for row in view)

    def bucket(self, x):
        # A collision causes only an extra equality test.
        return (x @ self.weights) & self.bits

    def reject(self, rows):
        x = windows(np.asarray(rows, "<u2"))
        seen = self.lookup[self.bucket(x)]
        rejects = np.zeros(len(rows), bool)
        for i, j in zip(*np.nonzero(seen), strict=True):
            if not rejects[i] and x[i, j].tobytes() in self.grams:
                rejects[i] = True
        return rejects

    def literal(self, x):
        return any(row.tobytes() in self.grams for row in windows(x))


def sources():
    a = old.e.records(old.s.hx.ROSTER)
    d = story.inputs(story.s.read("source", s.STORY))
    assert len(a) == 256 and len(d) == 226
    return a, d


def projection(palette, labels, docs, diagnostic=()):
    assert (
        len(labels) == grid.N and labels[0] == 0 and len(set(labels.tolist())) == grid.N
    )
    hole = palette.escape - grid.EXT

    def key(ch):
        i = palette.codes.get(ch, palette.escape)
        return i - grid.EXT if i >= grid.EXT else hole

    translate = {chr(int(label)): key(chr(int(label))) for label in labels[1:]}
    new = np.array([hole] + list(translate.values()) + [hole], dtype="<u2")
    assert len(new) == grid.N + 1

    def held():
        for record in docs:
            for field in [record["passage"], *record["questions"]]:
                yield [translate.get(ch, hole) for ch in field]
                yield [key(ch) for ch in field]
        for row in diagnostic:
            chars = [palette.keys[i] for i in row]
            yield [key(ch) for ch in chars]
            yield [translate.get(ch, hole) for ch in chars]

    return new, Screen(held()), hole


def projected(pin):
    graph = old.s.read("fit", s.GRAPH)
    course = c.read(c.BASE / "surprising-ink/train-data.json", pin)
    palette = grid.Grid.load(handwriting_page.GRID, graph["optics"]["grid"])
    assert palette.escape == graph["literal"]
    with np.load(
        c.check(BANK / ATLAS, course["files"][ATLAS]), allow_pickle=False
    ) as inp:
        labels = inp["labels"].copy()
    a, d = sources()
    # The 768 earlier strips enter the veto in both projections too.
    base, m = old.fit.old, old.fit.m
    record = base.read("material", old.s.hx.MATERIAL)
    diagnostic = np.fromfile(
        base.file(record, m.CODES), "<u2", offset=m.N * 24 * 2, count=2 * m.EXTRA * 24
    ).reshape(-1, 24)
    assert diagnostic.shape == (768, 24)
    table, screen, hole = projection(palette, labels, a + d, diagnostic)
    assert len(screen.grams) > 0
    return course, table, screen, hole


def convert(course, table, screen, hole, dest):
    report = {}
    with dest.open("xb") as out:
        for group in GROUPS:
            name = group + ".u16"
            path = c.check(BANK / name, course["files"][name])
            x = np.memmap(path, mode="r", dtype="<u2")
            assert x.size == 4194304 * SITES
            x = x.reshape(-1, SITES)
            n, kept, known, checked = 0, 0, 0, 0
            for i in range(0, len(x), 16384):
                y = table[x[i : i + 16384]]
                veto = screen.reject(y)
                if i in (0, len(x) - 16384):
                    assert all(
                        screen.literal(v) == t for v, t in zip(y, veto, strict=True)
                    )
                    checked += len(veto)
                y = y[~veto]
                out.write(y.tobytes())
                n += len(veto)
                kept += len(y)
                known += int(np.count_nonzero(y != hole))
                if n % 524288 == 0:
                    print(group, n, kept, known, flush=True)
            report[group] = dict(
                rows=n, vetoed=n - kept, kept=kept, known=known, literal=checked
            )
    return report


def histogram(data, order, hole):
    # The two marginal directions ignore crossings over gaps and article ends.
    total = np.zeros(grid.N, np.int64)
    bi = np.zeros(grid.N * grid.N, np.int32)
    live = 0
    for i in range(0, len(order), 32768):
        y = data[order[i : i + 32768]]
        total += np.bincount(y.ravel(), minlength=grid.N)
        a, b = y[:, :-1], y[:, 1:]
        z = (a != hole) & (b != hole)
        pair = a[z].astype(np.int32) * grid.N + b[z]
        np.add.at(bi, pair, 1)
        live += len(pair)
    assert total.sum() == len(order) * SITES and int(bi.sum()) == live
    total[hole] = 0
    assert bi.min() >= 0
    return total, bi.reshape(grid.N, grid.N)


def main(pin):
    assert pin == s.CORPUS
    t, b = s.begin(
        "course",
        *old.fit.CLOSURE,
        "research/reading_chain/study.py",
        "research/reading_chain/emit.py",
        "research/story_layout/reserve.py",
        "research/paired_type/emit.py",
        "research/surprising_ink/prepare.py",
    )
    with TemporaryDirectory(dir=s.W) as temp:
        root = Path(temp)
        course, table, screen, hole = projected(pin)
        reports = convert(course, table, screen, hole, root / WINDOWS)
        assert min(r["kept"] for r in reports.values()) >= 2000000
        assert (
            sum(r["known"] for r in reports.values())
            >= sum(r["rows"] * SITES for r in reports.values()) // 2
        )
        data = np.memmap(root / WINDOWS, dtype="<u2", mode="r").reshape(-1, SITES)
        assert len(data) == sum(r["kept"] for r in reports.values())
        order = (
            np.random.Generator(np.random.PCG64(s.SEED))
            .permutation(len(data))
            .astype("<i4")
        )
        train = order[: (len(order) // s.BATCH) * s.BATCH]
        assert len(order) - len(train) < s.BATCH and np.array_equal(
            np.sort(order), np.arange(len(data))
        )
        np.save(root / SCHEDULE, train.reshape(-1, s.BATCH))
        un, bi = histogram(data, train, hole)
        np.savez_compressed(root / COUNTS, un=un, bi=bi)
        files = {q.name: c.sha(q) for q in root.iterdir()}
        assert all(not (s.W / k).exists() for k in files)
        for key in files:
            (root / key).rename(s.W / key)
    s.finish(
        "course",
        t,
        b,
        verified=True,
        corpus=pin,
        files=files,
        coverage=reports,
        hole=hole,
        blocked=len(screen.grams),
        mapped=int(np.count_nonzero(table != hole)),
        windows=len(data),
        active=len(train),
        dropped=len(data) - len(train),
        steps=len(train) // s.BATCH,
        usable=int(un.sum()),
        pairs=int(bi.sum()),
        types=int(np.count_nonzero(un)),
        pair_types=int(np.count_nonzero(bi)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
