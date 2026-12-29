"""Use only pictured training passages and the four original optical mosaics."""

from collections import Counter
import sys
from PIL import ImageFont
import numpy as np
from research.ink_span import alphabet
from . import study as s
from .study import nav, old, c


def singles(columns, n):
    # A binary tile with more than one optical direction cannot name a unique
    # target. Even an arbitrary tie break here would bias the teacher.
    mapped = np.asarray(columns, dtype=np.int32)
    assert mapped.ndim == 1 and 0 < mapped.min() <= mapped.max() <= n
    counts = np.bincount(mapped, minlength=n + 1)
    out = np.full(n + 1, -1, np.int32)
    good = counts[mapped] == 1
    out[mapped[good]] = np.flatnonzero(good)
    return out


def chunks(rows, live):
    """Window-major, non-overlapping. Drop tails and broken runs in place."""
    assert rows.ndim == 3
    n = rows.shape[-1] // s.SIZE * s.SIZE
    ids = rows[:, :, :n].reshape(-1, s.SIZE)
    clips = live[ids]
    full = (ids > 0).all(axis=-1)
    valid = (clips >= 0).all(axis=-1)
    assert not (valid & ~full).any()
    return clips[valid].astype("<i2"), int(full.sum())


def harvest():
    data = nav.read("lessons", s.LESSONS)
    meta = nav.o.read("roster", nav.ROSTER)
    tiles = np.load(nav.file(data, "paint.npy"), allow_pickle=False)
    columns = np.load(
        c.check(nav.o.W / "columns.npy", meta["files"]["columns.npy"]),
        allow_pickle=False,
    )
    foundation = np.load(
        c.check(nav.o.W / "tiles.npy", meta["files"]["tiles.npy"]), allow_pickle=False
    )
    assert len(columns) == 7900 and len(tiles) == data["bank"]
    assert np.array_equal(foundation, tiles[: data["old"]])
    live = singles(columns, len(tiles))
    lessons = np.load(nav.file(data, "lessons.npy"), mmap_mode="r", allow_pickle=False)
    assert len(lessons) == data["rows"] == 136557
    samples = []
    coverage = Counter()
    for start in range(0, len(lessons), 1024):
        batch = lessons["x"][start : start + 1024]
        parts, total = chunks(batch, live)
        coverage["windows"] += int((batch[:, :, 0] != 0).sum())
        coverage["full"] += total
        coverage["admitted"] += len(parts)
        samples.append(parts)
    strips = np.concatenate(samples)
    assert len(strips) == coverage["admitted"] and coverage["windows"] == 542891
    assert strips.min() >= 0 and strips.max() < len(columns)
    coverage["directions"] = int(len(np.unique(strips)))
    coverage["unique_mapping"] = int((live != -1).sum())
    return strips, dict(coverage)


def crop(square, advance):
    ys, xx = np.nonzero(square)
    if not len(ys):
        raise ValueError("Blank optical glyph")
    # Preserve all visible ink, retaining the measured advance where possible.
    a = max(0, (32 - advance) // 2)
    lo = min(a, int(xx.min()))
    hi = max(a + advance, int(xx.max()) + 1)
    out = np.zeros_like(square)
    out[:, : hi - lo] = square[:, lo:hi]
    assert out.sum() == square.sum()
    return out, hi - lo


def faces(meta):
    with np.load(c.check(old.ALPHABET, meta["shapes"]), allow_pickle=False) as z:
        first = {k: v for k, v in z.items()}
    tiles = first["tiles"]
    widths = first["widths"]
    assert tiles.shape == (4, 7900, 32, 32) and widths.shape == (4, 7900)
    words = alphabet.vocab()
    cols = alphabet.columns(meta)
    new = np.zeros_like(tiles[2:])
    lengths = np.zeros_like(widths[2:])
    for j, (nf, digest) in enumerate(list(old.FONTS.items())[1:]):
        font = ImageFont.truetype(
            str(c.check(old.FONT_ROOT / nf, digest)), 26, index=2 if "noto" in nf else 0
        )
        for i, ids in enumerate(cols):
            advance = max(7, min(32, round(font.getlength(words[ids[0]]))))
            new[j, i], lengths[j, i] = crop(tiles[j + 2, i], advance)
    assert int(lengths.min()) >= 7 and int(lengths.max()) <= 32
    return first | dict(
        tiles=np.concatenate([tiles, new]), widths=np.concatenate([widths, lengths])
    )


def main(review):
    tic, b = s.begin(
        "course",
        s.R / "prepare.py",
        old.R / "alphabet.py",
        nav.path("lessons"),
        nav.o.path("roster"),
        s.cmrc.s.R / "cmrc.py",
        s.cmrc.s.R / "study.py",
    )
    decision = s.condition(review)
    _, meta = s.sources()
    strips, proof = harvest()
    material = faces(meta)
    widths = material["widths"]
    files = {
        s.ROWS: c.install(
            s.W / s.ROWS, lambda f: np.save(f, strips, allow_pickle=False)
        ),
        s.FACES: c.install(s.W / s.FACES, lambda f: np.savez(f, **material)),
    }
    assert np.array_equal(
        np.load(s.asset(dict(files=files), s.ROWS), allow_pickle=False), strips
    )
    with np.load(s.asset(dict(files=files), s.FACES), allow_pickle=False) as z:
        assert all(np.array_equal(z[k], v) for k, v in material.items())
    s.publish(
        "course",
        tic,
        b,
        files=files,
        decision=decision,
        lessons=s.LESSONS,
        optical=s.SCANNER,
        strips=len(strips),
        preparation=proof,
        marks=int(strips.size),
        n=meta["n"],
        widths=[dict(Counter(map(int, row))) for row in widths],
        fonts=old.FONTS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
