"""Observables of an answer change. No word indices or transcribed strings."""

from dataclasses import dataclass
import math
import numpy as np

from . import search_ink as optical


def distribution(z):
    q = np.exp(z - np.max(z))
    return q / q.sum()


def concentration(p):
    j = int(np.argmax(p))
    return [
        p[j],
        float(p @ p),
        -float(p @ np.log(np.maximum(p, 1e-300))),
        p[j] - np.partition(p, -2)[-2] if len(p) > 1 else p[j],
    ]


def relation(boxes, a, b):
    x = boxes[a]
    y = boxes[b]
    i = np.maximum(0, np.minimum(x[2:], y[2:]) - np.maximum(x[:2], y[:2])).prod()
    u = np.prod(x[2:] - x[:2]) + np.prod(y[2:] - y[:2]) - i
    return [float(a == b), i / u, np.linalg.norm(x - y)]


def relative(b):
    span = b[2:] - b[:2]
    return [*span, span.prod(), span[0] / span[1], *(0.5 * (b[:2] + b[2:]))]


def window(size, box):
    def one(a, b, total, frac, multiple):
        n = min(total, max(math.ceil(total * frac), multiple * (b - a)))
        left = min(total - n, max(0, (a + b - n) // 2))
        return int(left), int(left + n)

    x, u = one(box[0], box[2], size[0], 0.32, 2)
    y, v = one(box[1], box[3], size[1], 0.22, 6)
    return [x, y, u, v]


@dataclass
class Evidence:
    """Map and word-field evidence before the extra action."""

    space: object
    loc: np.ndarray
    rank: np.ndarray
    boxes: np.ndarray
    top: int
    features: list
    crop: list

    @classmethod
    def pick(cls, space, field, sites, question, budget):
        mass, atoms = field
        boxes = space.boxes / np.tile(space.size, 2)
        c = space.confidence
        loc = optical.log_map(space.boxes, space.size, mass, atoms)
        rank = optical.scores(c, np.zeros_like(c), loc)["map"]
        chosen = int(np.argmax(rank))
        crop = window(space.size, space.boxes[chosen])
        sub = np.subtract(crop[2:], crop[:2])
        scale = atoms[:, 2:] - atoms[:, :2]
        size = np.array(space.size)
        width, height = size
        q = 1 - np.asarray(question.convert("L"), np.float64) / 255.0
        active = np.where(q > 0.15)
        occupied = [np.ptp(i) + 1 if len(i) else 0 for i in active]
        feats = [
            width,
            height,
            width / height,
            width * height,
            *sites,
            *[n / (32 * m) for n, m in zip(size, sites[::-1], strict=True)],
            *sub,
            sub.prod() / size.prod(),
            *question.size,
            budget,
            *occupied,
            q.mean(),
            (q > 0.15).mean(),
            len(c),
            c.max(),
            c.mean(),
            c.std(),
            *[np.sum(c > threshold) for threshold in (0.1, 0.4, 0.8)],
            *concentration(mass),
            *(mass @ scale),
            *scale[mass.argmax()],
            loc.max(),
            loc[chosen],
            rank.max(),
            c[chosen],
            *relative(boxes[chosen]),
            *concentration(distribution(rank)),
        ]
        return cls(space, loc, rank, boxes, chosen, list(map(float, feats)), crop)

    def match(self, cue):
        sims = optical.affinity(self.space.codes, cue)
        both = self.rank + 16.0 * sims
        reply = optical.scores(self.space.confidence, sims)["reply"]
        a = int(np.argmax(both))
        b = int(np.argmax(reply))
        j = self.top
        top = np.max(sims)
        pm = distribution(self.rank)
        pc = distribution(both)
        pr = distribution(reply)
        f = [
            top,
            sims.mean(),
            sims.std(),
            sims[a],
            sims[b],
            sims[j],
            pm @ sims,
            top - sims[j],
            sims[a] - sims[j],
            sims[b] - sims[j],
            self.loc[a],
            self.loc[b],
            self.space.confidence[a],
            self.space.confidence[b],
            np.abs(pc - pm).sum(),
            np.abs(pr - pm).sum(),
            both[a] - self.rank[j],
            both[a] - both[j],
            *concentration(pc),
            *concentration(pr),
            *relation(self.boxes, a, j),
            *relation(self.boxes, b, j),
            *relation(self.boxes, a, b),
        ]
        return list(map(float, f))


def response(log, answer):
    stats = np.asarray(log, np.float64)
    if (
        stats.ndim != 2
        or stats.shape != (len(answer.decisions), 4)
        or not np.isfinite(stats).all()
    ):
        raise ValueError("Unexpected measured probabilities")
    cells = len(answer.displayed.ink)
    avg = stats.mean(0)
    f = [
        len(stats),
        cells,
        cells / len(stats),
        float(answer.complete),
        *stats[0],
        *avg,
        *stats[-1],
        *stats.min(0),
        *stats.max(0),
        *stats.std(0),
        -np.log(stats[:, 0]).sum(),
    ]
    return list(map(float, f))


def view(frame, variant):
    if variant == "blind":
        return frame["decisions"]
    if variant not in ("full", "blank"):
        raise ValueError(variant)
    return frame["decisions"] + frame[variant]


def early(example, variant):
    return example["features"] + view(example["first"], variant)


def late(example, name, variant):
    if name not in ("detail", "local"):
        raise ValueError(name)
    u = early(example, variant)
    v = view(example[name], variant)
    return (
        [float(name == "local")]
        + u
        + v
        + [a - b for a, b in zip(v, u[-len(v) :], strict=True)]
    )


def same(row, name):
    a, b = row["first"]["answer"], row[name]["answer"]
    return (a["visible"], a["stop"]) == (b["visible"], b["stop"])
