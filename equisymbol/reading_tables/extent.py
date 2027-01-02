"""Use both edges of a wide gap when the middle would be far from the original cut."""

import numpy as np
from .centres import Centres, contiguous, plane
from .forms import crop, encode, scale
from equisymbol.letter_parts import port


def spans(seq, positions, eligible):
    cells = [seq.original.cells[i] for i in positions]
    h = cells[0].height
    if not 12 <= h <= 280 or not any(i in eligible for i in positions):
        return
    img = plane(cells)
    gaps = np.flatnonzero((img >= 62).sum(axis=0) <= h * 0.03)
    if not len(gaps):
        return
    bands = np.split(gaps, 1 + np.flatnonzero(np.diff(gaps) > 1))
    if max(len(k) for k in bands) <= h * 0.12:
        return
    leading = np.unique([0, *[end[-1] + 1 for end in bands]])
    trailing = np.unique([*[start[0] for start in bands], img.shape[1]])
    x = 0
    for i, cell in zip(positions, cells):
        left, right = x, x + cell.width
        x = right
        if i not in eligible or port.meaning(seq.reading.cells[i]) in (" ", "\n", "\t"):
            continue
        for u in leading[np.abs(leading - left) <= 0.49 * h]:
            for v in trailing[np.abs(trailing - right) <= 0.49 * h]:
                if (
                    abs((u + v) - (left + right)) > 0.86 * h
                    or not 0.56 * h <= v - u <= 1.32 * h
                ):
                    continue
                sub = crop(img[:, u:v])
                if sub is None:
                    continue
                r, l = sub.shape
                if min(r, l) < 10 or not 0.63 <= l / r <= 1.32:
                    continue
                ink = sub >= 101
                if sum(np.count_nonzero(np.diff(ink, axis=k)) for k in (0, 1)) < 4.1 * (
                    r + l
                ):
                    continue
                yield i, encode(sub), int(u - left), int(v - right)


class Edges(Centres):
    def match(self, seq, cuts):
        choices, offset = super().match(seq, cuts)
        eligible = {
            i for i in range(len(cuts)) if i not in choices or choices[i][1] < 0.74
        }
        more = []
        for line in contiguous(cuts, seq):
            more.extend(spans(seq, line, eligible))
        for start in range(0, len(more), 48):
            batch = more[start : start + 48]
            similarities = scale(np.stack([v for _, v, _, _ in batch])) @ self.matrix.T
            for (i, _, a, b), scores in zip(batch, similarities):
                first = int(scores.argmax())
                code = int(self.code[first])
                label = chr(code)
                peak = float(scores[first])
                scores[self.code == code] = -2
                rival = float(scores.max())
                if i in choices:
                    old, retained, gap, face = choices[i]
                    rival = max(rival, retained if label != old else retained - gap)
                    if retained >= peak:
                        choices[i] = (
                            old,
                            retained,
                            min(
                                gap,
                                retained
                                - (peak if label != old else float(scores.max())),
                            ),
                            face,
                        )
                        continue
                choices[i] = (label, peak, peak - rival, int(self.face[first]))
                offset[i] = (a, b)
        return choices, offset
