"""Derive learning targets from the spatial response to a changed glyph."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import random
import numpy as np
from equisymbol.visual_dialogue import ink, spot_ink
from . import frames, sources, study as s
from .study import c

FOLDER = s.W / "companions"
NAME = "fields.npz"
LABELS = "changes.jsonl.gz"


def response(left, right):
    """Return integer zeroth and doubled first moments at pixel centres."""
    if left.size != right.size:
        raise ValueError("Moving frame")
    a = np.asarray(left.convert("L"), dtype=np.int32)
    b = np.asarray(right.convert("L"), dtype=np.int32)
    sq = (a - b) ** 2
    x = sq.sum(0, dtype=np.int64)
    y = sq.sum(1, dtype=np.int64)
    denom = int(x.sum())
    assert denom == int(y.sum()) and denom >= 0
    if not denom:
        return None

    def moment(w):
        return int(w @ (2 * np.arange(len(w), dtype=np.int64) + 1))

    return (denom, moment(x), moment(y))


def centre(moments):
    m, x, y = moments
    if m <= 0:
        raise ValueError("No visible response")
    return (x / (2 * m), y / (2 * m))


def generate(excluded, n=s.N):
    rng = random.Random(s.SEED)
    alphabet = [word for word in sources.basic() if word not in excluded]
    pools = {lang: frames.pools(lang) for lang in ("en", "zh")}
    if len(alphabet) < 2:
        raise ValueError("Insufficient teaching population")
    seen = set()
    for i in range(n):
        lang = ("en", "zh")[i % 2]
        discarded = Counter()
        for _ in range(128):
            subjects = rng.sample(alphabet, 2)
            face = bool(rng.randrange(2))
            damage = rng.randrange(32)
            # Freeze the reading environment, vary one lexical role.
            frame = rng.choice(rng.choice(pools[lang]))
            if len({ink.letter(ch, face).original().size for ch in subjects}) != 1:
                discarded["shape"] += 1
                continue
            lines = [frame.replace("@", ch) for ch in subjects]
            pictures = [ink.snapshot(q, serif=face, damage=damage) for q in lines]
            w, h = pictures[0].size
            if (
                pictures[1].size != (w, h)
                or w > spot_ink.MAX_WH[0]
                or h > spot_ink.MAX_WH[1]
            ):
                discarded["size"] += 1
                continue
            moments = response(*pictures)
            if moments is None:
                discarded["no_change"] += 1
                continue
            rgb = [ink.visual_hash(im) for im in pictures]
            if any(x in seen for x in rgb):
                discarded["duplicate"] += 1
                continue
            seen.update(rgb)
            yield (
                dict(
                    index=i,
                    lang=lang,
                    subjects=subjects,
                    frame=frame,
                    serif=face,
                    damage=damage,
                    size=[w, h],
                    rgb=rgb,
                    moments=moments,
                    rejected=dict(discarded),
                ),
                pictures,
            )
            break
        else:
            raise ArithmeticError("Consecutive failed substitutions")


def write(folder, exclude, start, n=s.N):
    omitted = Counter()
    tags = Counter()
    positions = []
    shapes = []
    digits = []
    names = set()
    touches = set()
    offsets = [0]
    labels = []
    masks = []
    for rec, images in generate(exclude, n):
        tags[rec["lang"]] += 1
        omitted.update(rec["rejected"])
        names.update(rec["subjects"])
        touches.update(exclude.intersection(rec["frame"]))
        moments = rec["moments"]
        digits.append(moments[0])
        xy = centre(moments)
        for image in images:
            assert all(0 <= p < w for p, w in zip(xy, image.size, strict=True))
            x = spot_ink.sample(image)
            positions.append(xy)
            shapes.append(image.size)
            masks.append(x.ravel())
            offsets.append(offsets[-1] + x.size)
        labels.append(rec)
        if len(labels) % 1024 == 0:
            print("pairs", len(labels), round(c.cost(start)["wall_s"], 2), flush=True)
    assert len(masks) == 2 * n and not names & exclude
    arrays = dict(
        wh=np.asarray(shapes, np.int32),
        centres=np.asarray(positions, np.float32),
        raw=np.concatenate(masks),
        offsets=np.asarray(offsets, np.int64),
    )
    del masks
    files = {
        LABELS: c.rows(folder / LABELS, labels),
        NAME: c.install(folder / NAME, lambda stream: np.savez(stream, **arrays)),
    }
    return dict(
        pairs=n,
        images=2 * n,
        subjects=len(names),
        unvaried_excluded=len(touches),
        varied_excluded=0,
        rejected=dict(omitted),
        by_language=dict(tags),
        files=files,
        bytes=int(arrays["raw"].size),
        contrast_range=[min(digits), max(digits)],
    )


def check(path, rows):
    with np.load(path, allow_pickle=False) as fields:
        x = fields["raw"]
        wh = fields["wh"]
        off = fields["offsets"]
        centres = fields["centres"]
        assert x.dtype == np.uint8 and len(x) == off[-1] and off[0] == 0
        assert len(wh) == len(centres) == 2 * rows and np.array_equal(
            np.prod((wh + 1) // 2, axis=1), np.diff(off)
        )
        assert np.array_equal(wh[::2], wh[1::2]) and np.array_equal(
            centres[::2], centres[1::2]
        )
        assert (
            np.isfinite(centres).all() and (centres >= 0).all() and (centres < wh).all()
        )
        assert set(fields.files) == {"wh", "centres", "raw", "offsets"}
    return path


def main(pin):
    t = s.begin("companions")
    source, files = s.load("sources", pin)
    if FOLDER.exists() or not source["qualified"]:
        raise ValueError("Source gate or existing release")
    files.update(c.pins([s.R / "companions.py"]))
    exclude = set(c.read(s.FRAMES / "excluded.json", source["files"]["excluded.json"]))
    assert len(exclude) == source["excluded"]
    with TemporaryDirectory(dir=s.W) as tmp:
        base = Path(tmp)
        info = write(base, exclude, t)
        check(c.check(base / NAME, info["files"][NAME]), s.N)
        c.verify(files)
        base.rename(FOLDER)
    s.publish("companions", t, files, source=pin, **info)


if __name__ == "__main__":
    main(*sys.argv[1:])
