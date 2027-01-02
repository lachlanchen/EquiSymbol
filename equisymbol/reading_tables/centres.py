"""Use nearby gutters to compare full ink to a printed shape. Retain every raw camera strip."""

from dataclasses import replace
import numpy as np
from . import stream
from .forms import Observer, scale, encode, crop
from equisymbol.letter_parts import port


def contiguous(cuts, seq):
    indexes = []
    for i, block in enumerate(cuts):
        if indexes and (
            block is None
            or cuts[indexes[-1]][2] != block[0]
            or cuts[indexes[-1]][1::2] != block[1::2]
        ):
            yield indexes
            indexes = []
        if block is not None:
            g = seq.original.cells[i]
            if (g.width, g.height) != (block[2] - block[0], block[3] - block[1]):
                raise ValueError("Unaligned camera strip")
            indexes.append(i)
    if indexes:
        yield indexes


def plane(cells):
    value = np.concatenate(
        [
            np.frombuffer(g.rgba, dtype=np.uint8).reshape(g.height, g.width, 4)[:, :, 1]
            for g in cells
        ],
        axis=1,
    )
    paper = int(np.bincount(value.ravel(), minlength=256).argmax())
    relative = np.abs(value.astype(np.int16) - paper)
    return np.minimum(255.0, relative * (255.0 / max(44, int(relative.max())))).astype(
        np.uint8
    )


def hypotheses(seq, positions):
    raw = [seq.original.cells[i] for i in positions]
    h = raw[0].height
    if not 12 <= h <= 280:
        return
    img = plane(raw)
    density = (img >= 62).sum(axis=0)
    gaps = np.flatnonzero(density <= h * 0.03)
    if len(gaps):
        runs = np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1)
        points = [(int(run[0]) + int(run[-1]) + 1) // 2 for run in runs]
    else:
        points = []
    valid = np.unique([0, *points, img.shape[1]])
    x = 0
    for g, i in zip(raw, positions):
        left, right = x, x + g.width
        x = right
        if (
            port.meaning(seq.reading.cells[i]) in (" ", "\t", "\n")
            or not 0.4 * h <= g.width <= 1.65 * h
        ):
            continue
        before = valid[np.abs(valid - left) <= h * 0.45]
        after = valid[np.abs(valid - right) <= h * 0.45]
        if not len(before) or not len(after):
            continue
        used = set()
        for u in before:
            for v in after:
                if (
                    not 0.56 * h <= v - u <= 1.42 * h
                    or abs((u + v) - (left + right)) > h * 0.77
                ):
                    continue
                patch = crop(img[:, u:v])
                if patch is None:
                    continue
                rows, cols = patch.shape
                if min(rows, cols) < 10 or not 0.63 <= cols / rows <= 1.32:
                    continue
                ink = patch >= 101
                if sum(np.count_nonzero(np.diff(ink, axis=k)) for k in (0, 1)) < 4.1 * (
                    rows + cols
                ):
                    continue
                vec = encode(patch)
                if vec.tobytes() in used:
                    continue
                used.add(vec.tobytes())
                yield i, vec, int(u - left), int(v - right)


class Centres(Observer):
    """One alternative can win only against every other distinct character at this position."""

    def match(self, seq, cuts):
        candidates = []
        proposals = {}
        offsets = {}
        for run in contiguous(cuts, seq):
            candidates.extend(hypotheses(seq, run))
        for batch in range(0, len(candidates), 48):
            subset = candidates[batch : batch + 48]
            similarities = scale(np.stack([v for _, v, _, _ in subset])) @ self.matrix.T
            for (position, _, a, b), values in zip(subset, similarities):
                known = proposals.setdefault(position, {})
                for _ in range(2):
                    first = int(values.argmax())
                    char = chr(int(self.code[first]))
                    peak = float(values[first])
                    if char not in known or known[char][0] < peak:
                        known[char] = (peak, int(self.face[first]), a, b)
                    values[self.code == ord(char)] = -2.0
        scores = {}
        for position, choices in proposals.items():
            result = sorted(choices, key=lambda k: (-choices[k][0], k))
            char = result[0]
            peak, face, a, b = choices[char]
            scores[position] = (char, peak, peak - choices[result[1]][0], face)
            offsets[position] = (a, b)
        return scores, offsets

    def apply_at(self, seq, cuts):
        values, shifts = self.match(seq, cuts)
        adjusted, record = self.choose(seq, values)
        for item in record["changes"]:
            item["horizontal_shift"] = shifts[item["index"]]
        return adjusted, record


def correct(base, original, templates):
    pair, adjust = templates.apply_at(original, base.picture["cuts"])
    if pair.original != original.original:
        raise ValueError("A revised interpretation changed the input")
    if pair.reading == original.reading:
        return replace(base, trace=dict(base.trace, changes=adjust))
    doc = port.show_pair(pair.eqr, "table", None)
    rows = stream.grid(doc.text)
    if [[v.span for v in row] for row in rows] != [
        [v.span for v in row] for row in base.rows
    ]:
        raise ValueError("Revised reading changed the partition")
    return stream.Table(
        doc,
        rows,
        dict(base.picture, source=port.stamp(doc.eqr)),
        dict(base.trace, changes=adjust),
    )
