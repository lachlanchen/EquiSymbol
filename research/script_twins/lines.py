"""Practice both forms using training paragraphs and questions only."""

from collections import Counter
import sys

import cv2
import numpy as np

from equisymbol import line_alphabet as a, visual_grid as g
from research.paired_type import material as zh
from research.open_reading import corpus as d, reserve as ro, lines as prior
from . import inventory, reserve, study as s
from .study import c, old

N = 65536
READ = 49152
COLS = prior.COLS
X, Y, LEDGER = prior.X, prior.Y, prior.LEDGER


def transcribe(forms, st):
    # When several alternate spellings exist this is character augmentation,
    # independent of meaning or orthographic context.
    m = {}
    for x, v in st.items():
        for y in v:
            if forms.aliases.get(y) == x:
                m[x] = y
                break
    return str.maketrans(m)


def samples(stats, forms):
    rng = np.random.default_rng(s.SEED + 1)
    docs = [p for p in d.strings("zh") if len(p) >= 12]
    stats["training_fields"] = len(docs)
    maps = [zh.cmap(i) for i in range(len(zh.FACES))]
    inventory_keys = [x for base, alt in sorted(forms.new.items()) for x in (base, alt)]
    missing = set(inventory_keys) - maps[0]
    if missing:
        raise ValueError(f"Primary face missing {len(missing)} of the covered labels")
    cycle = zh.permutations(inventory_keys, rng)
    change = transcribe(forms, inventory.maps()[1])
    stats["substitution_types"] = len(change)
    for j in range(N):
        for _ in range(128):
            if j < READ:
                pid = int(rng.integers(len(docs)))
                text = docs[pid]
                length = min(len(text), int(rng.integers(15, 28)))
                start = int(rng.integers(len(text) - length + 1))
                original = text[start : start + length]
                part = original.translate(change)
                assert len(part) == len(original)
                if part != part.strip() or original == part:
                    stats["retry_no_change_or_outer_space"] += 1
                    continue
                source = (pid, start)
            else:
                source = None
                part = "".join(next(cycle) for _ in range(24))
            face = int(rng.choice(5, p=[0.29, 0.15, 0.29, 0.18, 0.09]))
            size = int(rng.integers(16, 37))
            track = float(rng.uniform(0, 1.65)) if rng.random() < 0.4 else 0.0
            crop, sub = zh.paint(part, maps, face, size, track)
            if crop is None:
                stats["retry_" + sub] += 1
                continue
            image, values = zh.augment(crop, rng)
            if source:
                stats["substitutions"] += sum(
                    x != y for x, y in zip(original, part, strict=True)
                )
            stats["font_" + str(face)] += 1
            stats["fallback_cells"] += sub
            yield (
                part,
                image,
                dict(source=source, face=face, size=size, tracking=track, **values),
            )
            break
        else:
            raise ValueError("Could not draw a printable practice line")


def check(y, split):
    assert y.shape == (N, COLS) and y.min() == 0 and y.max() < g.SIZE + g.N
    assert np.array_equal(y[:, 1:] != 0, np.arange(COLS - 1) < y[:, :1])
    repeats = ((y[:, 2:] > 0) & (y[:, 2:] == y[:, 1:-1])).sum(1)
    assert min(y[:, 0]) >= 1 and np.max(y[:, 0] + repeats) <= a.WIDTH // a.STRIDE
    counts = np.bincount(y[READ:, 1:].ravel(), minlength=g.SIZE + g.N)
    ix = np.flatnonzero(split)
    assert set(np.flatnonzero(counts[g.SIZE :])) == set(ix)
    assert set(np.flatnonzero(counts[g.EXT : g.SIZE])) == set(ix)
    freq = counts[np.concatenate((ix + g.SIZE, ix + g.EXT))]
    assert int(freq.sum()) == 24 * (N - READ)
    return [int(freq.min()), int(freq.max())]


def main(pin):
    paths = [p for p, _ in zh.FACES]
    t, b = s.begin(
        "strips",
        s.R / "lines.py",
        s.R / "inventory.py",
        s.R / "reserve.py",
        old.R / "corpus.py",
        old.R / "lines.py",
        old.R / "reserve.py",
        *prior.SOURCE,
        *inventory.FILES,
        *paths,
        c.check(s.path("reservation"), pin),
    )
    assert not set(map(c.sha, paths)) & {c.sha(v[0]) for v in ro.FACES.values()}
    cv2.setNumThreads(1)
    doc = s.read("reservation", pin)
    forms = inventory.validate(c.read(s.file(doc, reserve.FORMS)))
    codes = forms.codes
    stats = Counter()
    y = np.zeros((N, COLS), "<u2")
    files = {}

    def generate(out):
        for i, (part, pic, m) in enumerate(samples(stats, forms)):
            value = [codes.get(x, forms.grid.escape) for x in part]
            assert (
                pic.shape == (a.HEIGHT, a.WIDTH) and pic.any() and pic.dtype == np.uint8
            )
            assert 1 < len(value) < COLS
            y[i, : 1 + len(value)] = [len(value), *value]
            stats["lines"] += 1
            stats["source" if m["source"] else "coverage"] += 1
            stats["cells"] += len(value)
            stats["new_form_cells"] += sum(v >= g.SIZE for v in value)
            stats["escape"] += value.count(forms.grid.escape)
            raw = pic.tobytes()
            out.write(raw)
            if (i + 1) % 4096 == 0:
                print("lines", i + 1, N, round(c.cost(t)["wall_s"], 2), flush=True)
            yield dict(
                ordinal=i,
                labels=c.digest(y[i].tobytes()),
                image_sha256=c.digest(raw),
                **m,
            )
        assert stats["lines"] == N and stats["source"] == READ

    def save(out):
        files[LEDGER] = c.rows(s.W / LEDGER, generate(out))

    files[X] = c.install(s.W / X, save)
    assert (s.W / X).stat().st_size == N * a.HEIGHT * a.WIDTH
    bounds = check(y, forms.split)
    files[Y] = c.install(s.W / Y, lambda fd: fd.write(y.tobytes()))
    s.finish(
        "strips",
        t,
        b,
        reservation=pin,
        seed=s.SEED + 1,
        stats=stats,
        coverage_counts=bounds,
        active_labels=len(np.unique(y[:, 1:])) - 1,
        files=files,
        source=d.FILES["zh"]["train"][1],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
