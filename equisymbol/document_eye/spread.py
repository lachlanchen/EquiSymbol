"""Choose and assemble two sheets without transcribing them.

Pair ranks a reading by the joint direction of two pages. All comparisons
after rounding the vector coordinates are exact. The two photographs reach
the same visual writer and fit the same budget as a single observation.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import pages, routes, embedding, library

K = 1 << 14
LIMIT = 2048
PAD = 16


def lattice(vectors):
    if vectors.ndim not in (1, 2) or vectors.shape[-1] != embedding.WIDTH:
        raise ValueError("Unexpected visual coordinates")
    routes._unit(vectors, vectors.shape)
    # Float32 inputs shifted by a power of two are exactly representable.
    z = np.rint(vectors.astype(np.float64) * K)
    norm = np.sum(z * z, axis=-1)
    if not np.all((norm >= K * K * 0.99) & (norm <= K * K * 1.01)):
        raise ValueError("The fixed integer comparison requires unit vectors")
    return z.astype(np.int16)


@dataclass(frozen=True)
class Pair:
    sheets: tuple[int, int]
    ties: int
    signed_square: int
    norm: int
    examined: int
    degenerate: int
    shortlist: int

    def record(self):
        return dict(
            numbers=list(self.sheets),
            ties=self.ties,
            numerator=str(self.signed_square),
            denominator=self.norm,
            pairs=self.examined,
            zero_sums=self.degenerate,
            final_bin=self.shortlist,
        )


class Search:
    """An integer Gram matrix per PDF. No query is cached."""

    def __init__(self, frames):
        n = len(frames.identities)
        if not 2 <= n <= LIMIT:
            raise ValueError("Choose a document with at least two pages")
        self.table = lattice(frames.vectors)
        if self.table.shape != (n, embedding.WIDTH):
            raise ValueError("Different page count")
        self.table.setflags(write=False)
        x = self.table.astype(np.float64)
        # Each partial sum is an integer of magnitude below 2^40. These
        # binary64 products and sums therefore have no rounding error.
        gram = (x @ x.T).astype(np.int64)
        diag = gram.diagonal().copy()
        gram *= 2
        gram += diag[:, None]
        gram += diag
        if np.any(gram < 0) or np.any(gram >= 1 << 31):
            raise ArithmeticError("Out-of-range pair length")
        self.norm = gram.astype(np.int32)
        self.norm.setflags(write=False)

    def best(self, vector):
        query = lattice(vector)
        if query.ndim != 1:
            raise ValueError("Supply one visual question")
        dot = (self.table.astype(np.float64) @ query.astype(np.float64)).astype(
            np.int64
        )
        if np.max(np.abs(dot)) >= 1 << 29:
            raise ArithmeticError("Out-of-range page evidence")
        n = len(dot)
        # No signed-square product reaches 2^60. A final cross product can
        # exceed int64. Leave it to unbounded integers only on the last bin.
        winning = None
        pick = None
        shortlist = ties = 0
        degenerate = 0
        for i in range(n - 1):
            a = dot[i] + dot[i + 1 :]
            norm = self.norm[i, i + 1 :]
            valid = norm != 0
            degenerate += int(len(valid) - np.count_nonzero(valid))
            if not valid.any():
                continue
            signed = a * np.abs(a)
            lower = np.full(len(signed), -(1 << 62), dtype=np.int64)
            np.floor_divide(signed, norm, out=lower, where=valid)
            best = int(lower.max())
            if winning is None or best > winning:
                pick = None
                shortlist = ties = 0
                winning = best
            if best == winning:
                for j in np.flatnonzero(lower == best):
                    shortlist += 1
                    candidate = i, int(j) + i + 1, int(signed[j]), int(norm[j])
                    diff = (
                        1
                        if pick is None
                        else candidate[2] * pick[3] - pick[2] * candidate[3]
                    )
                    if diff > 0:
                        pick = candidate
                        ties = 1
                    elif diff == 0:
                        ties += 1
        if pick is None:
            raise ValueError("No pair has a direction")
        return Pair(
            (pick[0] + 1, pick[1] + 1),
            ties,
            pick[2],
            pick[3],
            n * (n - 1) // 2,
            degenerate,
            shortlist,
        )


def pair_of_ranks(frames, vector):
    scores = frames.scores(vector)
    if len(scores) < 2:
        raise ValueError("Choose a document with at least two pages")
    order = np.argsort(-scores, kind="stable")[:2]
    return tuple(int(n) + 1 for n in order)


def arrangement(a, b):
    def option(w, h, horizontal):
        return (w * h, max(w, h), int(not horizontal), w, h)

    w1, h1 = a
    w2, h2 = b
    _, _, axis, w, h = min(
        option(w1 + PAD + w2, max(h1, h2), True),
        option(max(w1, w2), h1 + PAD + h2, False),
    )
    if max(w, h) > 16384 or w * h > 32000000:
        raise ValueError("Supply two smaller pages")
    offset = (w1 + PAD, 0) if not axis else (0, h1 + PAD)
    return (w, h), [(0, 0, w1, h1), (*offset, offset[0] + w2, offset[1] + h2)]


def compose(left, right):
    """Return the exact cuts in reading order. Never downsample either page here."""
    pair = pages.photo(left), pages.photo(right)
    size, boxes = arrangement(*(x.size for x in pair))
    frame = Image.new("RGB", size, "white")
    cuts = []
    for pic, box in zip(pair, boxes, strict=True):
        frame.paste(pic, box)
        key = pages.identity(pic)
        if pages.identity(frame.crop(box)) != key:
            raise ArithmeticError("Page cut changed while assembling spread")
        cuts.append(dict(box=list(box), rgb=key))
    return frame, cuts


def from_pdf(data, selected, *, frames=None):
    if (
        not isinstance(selected, (tuple, list))
        or len(selected) != 2
        or any(not isinstance(x, int) or isinstance(x, bool) or x < 1 for x in selected)
        or selected[0] == selected[1]
    ):
        raise ValueError("Select two different, one-based page numbers")
    positions = sorted(selected)
    raw = library.source(data)
    if not isinstance(raw, bytes):
        raise ValueError("Supply a PDF")
    with library.pdf(raw) as doc:
        if positions[-1] > len(doc):
            raise ValueError("Page outside this document")
        frame, cuts = compose(*(library.render(doc, n - 1) for n in positions))
        count = len(doc)
    if frames is not None and (
        len(frames.identities) != count
        or any(
            frames.identities[n - 1] != cut["rgb"]
            for n, cut in zip(positions, cuts, strict=True)
        )
    ):
        raise ArithmeticError("Page differs from its visual directory")
    return frame, dict(
        book=None,
        number=positions[0],
        numbers=positions,
        count=count,
        pdf=pages.sha(raw),
        rgb=pages.identity(frame),
        sheets=cuts,
        rank=None,
    )
