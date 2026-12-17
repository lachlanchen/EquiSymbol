"""Build the calibration and training strips. Sources and label geometry stay local."""

from __future__ import annotations
from time import perf_counter
from random import Random
from collections import Counter, defaultdict
from functools import lru_cache
import sys

import numpy as np
from equisymbol import page_flow as flow
from equisymbol.drawing_bands import scope
from research.answer_transfer.printer import Stamp
from research.reading_transfer import corpus
from research.question_change import paths as d
from research.inline_reading import sources as s
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.stream_legend import sha, write, read

from . import drawings as a, sources

FIT, VAL = 131072, 8192
W = 384
RULE = "3497d61c65ffce884f453325083d23c3b1c50f0cca18f398244d9dceed1cfec7"
OUT = a.PUBLIC / "lines.json"
LINES = a.LOCAL / "lines.npy"
RANGES = a.LOCAL / "bounds.npy"
SEED = 616851


def load():
    assert sha(d.POPULATION) == a.TRAINING
    groups = defaultdict(list)
    passages = defaultdict(set)
    both = defaultdict(set)
    entries = 0
    # Do not let a question asked on two different pages carry a second label.
    for z in load_rows(corpus.ROWS, read(d.POPULATION)["private"]["rows.jsonl.gz"]):
        p = z["passage"]
        q = z["question"]
        k = z["corpus"]
        group = s.h(p.encode())
        cal = int(group[:8], 16) % 16 == 1
        passages[cal].add(group)
        both[cal].add(s.h(q.encode()))
        lang = "zh" if k in d.ZH else "en"
        groups[cal, lang].append((k, p, q))
        entries += 1
    assert not passages[True].intersection(passages[False]) and entries == d.COUNT
    reject = both[0].intersection(both[1]) | passages[True] | passages[False]
    sizes = [len(passages[k]) for k in (False, True)]
    return groups, reject, sizes


@lru_cache(maxsize=40000)
def ordinary(font, c, overhang):
    z = font.stamp(c)
    if z is None or not z.paint.size or not overhang:
        return z
    u, _, v, _ = s.box(z.paint)
    shift = max(0, -z.offset[0] - u)
    adv = max(z.advance + shift, float(z.offset[0] + shift + v))
    return Stamp(adv, (shift + z.offset[0], z.offset[1]), z.paint)


def geometry(line, intervals):
    """Inclusive min and max left/right edge coordinates for the same exterior ink."""
    live = np.flatnonzero(line.any(0))
    out = []
    for left_edge, r in intervals:
        before = live[live < left_edge]
        after = live[live > r]
        low = int(before[-1] + 1) if before.size else 0
        high = int(after[0] - 1) if after.size else W - 1
        assert low <= left_edge <= r <= high
        out.append([left_edge, r, low, high])
    return out


def strips(cal, limit, features, atlas, all_labels, reject, offset):
    rng = Random(SEED + int(cal))
    groups, fonts, ids, raw_indices, originals, canonical = features
    stats = Counter()
    books = Counter()
    used = set()
    places = Counter()
    plain = limit // (2 if cal else 4)
    counts = [0] * plain + [1 + (i % 4) for i in range(limit - plain)]
    rng.shuffle(counts)
    cv = Counter()

    def mark():
        # Half common 48 px training views. Half native book ink where available.
        native = bool(rng.getrandbits(1))
        k = rng.choice(raw_indices if native else ids)
        im = originals[k] if native else canonical[k]
        n = rng.randint(16, 32)
        gap = rng.randint(1, 6)
        tile = a.resized(im, n)
        box = s.box(tile)
        if not box:
            return None
        return Stamp(n + 2 * gap, (gap, -round(n * 0.94) + rng.randint(-2, 2)), tile), box, k, native

    for i, num in enumerate(counts):
        lang = s.LANGS[(i // 2) % 2]
        view = s.rr.VIEWS[i % 2]
        font = fonts[lang, view]
        for attempt in range(400):
            k, p, q = rng.choice(groups[cal, lang])
            short = rng.random() < 0.22 and len(q) >= 10 and s.h(q.encode()) not in reject
            text = q if short else p
            start = rng.randint(0, max(0, len(text) - (34 if lang == "en" else 14)))
            chunk = text[start : start + 70]
            visible = [j for j, c in enumerate(chunk) if not c.isspace()]
            if len(visible) < max(5, num + 1):
                continue
            # Adjacent cells and distant distractors are both legal.
            budget = (13 if lang == "en" else 9) if num >= 2 else (19 if lang == "en" else 11)
            changed = set(rng.sample(visible[:budget], num))
            line = np.zeros((60, W), np.uint8)
            sent = []
            intervals = []
            x = 8.0
            for j, c in enumerate(chunk):
                if j in changed:
                    atom = mark()
                    if atom is None:
                        break
                    stamp, box, index, native = atom
                else:
                    stamp = ordinary(font, c, num > 0)
                    if stamp is None:
                        break
                left = round(x) + stamp.offset[0]
                y = 40 + stamp.offset[1]
                h, w = stamp.paint.shape
                if left + w > W - 8 or left < 0 or y < 0 or y + h > 60:
                    break
                mask = line[y : y + h, left : left + w]
                np.maximum(mask, stamp.paint, out=mask)
                if j in changed:
                    intervals.append((left + box[0], left + box[2] - 1))
                    sent.append((index, native))
                x += stamp.advance
            if x < W * 0.60 or len(sent) != num:
                continue
            try:
                page, _ = flow.bands(255 - line)
            except ValueError:
                continue
            if len(page.boxes) != 1:
                continue
            y, t, small = scope(line, page.boxes, 0)
            if not line[y:t].any():
                continue
            if any(
                line[:y, left_edge : r + 1].any() or line[t:, left_edge : r + 1].any()
                for left_edge, r in intervals
            ):
                continue
            ranges = geometry(line[y:t], intervals)
            atlas[offset + i] = small
            if ranges:
                all_labels[offset + i, :num] = ranges
            for index, raw in sent:
                used.add(index)
                places["grayscale" if raw else "common"] += 1
            stats[k] += 1
            cv["question" if short else "passage"] += 1
            books[f"{lang}-{view}"] += 1
            break
        else:
            raise RuntimeError("Insufficient training sources")
        if (i + 1) % 16384 == 0:
            print(cal, i + 1, flush=True)
    assert set(stats) == set(d.NAMES)
    return dict(
        corpora=stats,
        fragments=cv,
        faces=books,
        counts={str(k): v for k, v in Counter(counts).items()},
        drawings=places,
        unique=len(used),
    )


def binding(pin):
    assert sha(a.PUBLIC / "training.md") == RULE and sha(sources.OUT) == pin
    z = read(sources.OUT)
    assert z["drawings"] == sha(a.OUT)
    return dict(
        policy=RULE,
        script=sha(__file__),
        test=pin,
        drawings=z["drawings"],
        population=a.TRAINING,
        code={
            k: sha(k)
            for k in [
                "equisymbol/drawing_bands.py",
                "equisymbol/alphabet_lines.cpp",
                "equisymbol/page_flow.py",
                "research/answer_transfer/printer.py",
                "research/reading_confirmation/reserve.py",
            ]
        },
    )


def main(pin):
    start = perf_counter()
    root = bounds(7, False)
    lock = binding(pin)
    if OUT.exists():
        raise FileExistsError("Measured course")
    assert sha(a.FIT) == read(a.OUT)["fit"]
    _, pre = a.material()
    with np.load(a.FIT, allow_pickle=False) as t:
        idx = t["ids"]
        original = t["original"]
        raw = t["raw"]
        split = t["calibration"]
    groups, reject, pop = load()
    print("training, calibration", pop, len(idx), len(reject), flush=True)
    font = s.fonts()
    atlas = np.lib.format.open_memmap(LINES, mode="w+", shape=(FIT + VAL, 32, W), dtype=np.uint8)
    labels = np.full((FIT + VAL, 4, 4), -1, dtype=np.int16)
    canonical = pre[idx]
    logs = {}
    for flag, size, offset in [(False, FIT, 0), (True, VAL, FIT)]:
        ids = np.flatnonzero(split == flag).tolist()
        direct = np.flatnonzero((split == flag) & raw).tolist()
        features = groups, font, ids, direct, original, canonical
        report = strips(flag, size, features, atlas, labels, reject, offset)
        logs["calibration" if flag else "training"] = report
        print(report, perf_counter() - start, flush=True)
    atlas.flush()
    del atlas
    np.save(RANGES, labels)
    write(
        OUT,
        dict(
            bindings=lock,
            seed=SEED,
            counts=logs,
            sources=pop,
            lines=sha(LINES),
            labels=sha(RANGES),
            cost=receipt(root, start),
        ),
    )
    print(sha(OUT))


if __name__ == "__main__":
    main(sys.argv[1])
