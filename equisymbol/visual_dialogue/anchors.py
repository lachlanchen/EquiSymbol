"""Global optical addresses for pictures printed into a question.

A positional hint, an input string and an answer are equally unnecessary.
All positions come from the photograph. The atlas is a set of images linked
to entries. Competition is over *names*, not over individual translations.
"""

from dataclasses import dataclass, asdict
import numpy as np
import cv2

from . import shape_names as sn, spot_ink

H, W = 36, 28
MINIMUM = 0.94
GAP = 0.017
FLOOR = 0.923
SAFE = FLOOR - 1e-6
MAX_PROPOSALS = 4096
MAX_SURVIVORS = 32768


def proposals(image):
    """Row-major centres. The compositor has a 25-square interior, top left (1,5)."""
    if min(image.size) < 8 or any(
        n > limit for n, limit in zip(image.size, spot_ink.MAX_WH, strict=True)
    ):
        return None
    src = np.asarray(sn.grey(image))
    h, w = src.shape
    if h < H or w < W:
        return None
    mask = cv2.integral((src < 159).astype(np.uint8), sdepth=cv2.CV_32S)

    def box(y, x, a, b):
        def part(i, j):
            return mask[i : i + h - H + 1, j : j + w - W + 1]

        return part(y + a, x + b) + part(y, x) - part(y + a, x) - part(y, x + b)

    core = box(5, 1, 25, 25)
    spare = box(0, 0, H, W) - core
    valid = (core >= 8) & (spare <= 2)
    count = int(valid.sum())
    if count == 0 or count > MAX_PROPOSALS:
        return count, None, None
    y, x = np.nonzero(valid)
    samples = np.lib.stride_tricks.sliding_window_view(src, (H, W))[y, x]
    centers = np.stack([x + W // 2, y + H // 2], axis=1)
    return count, centers, samples


def unit(batch):
    ink = np.maximum(231.0 - batch.astype(np.float64), 0).reshape(len(batch), H * W)
    norms = np.linalg.norm(ink, axis=1, keepdims=True)
    return ink / np.maximum(norms, 1.0)


def group(x):
    blocks = x.reshape(len(x), H // 4, 4, W // 4, 4)
    return np.sqrt((blocks * blocks).sum(axis=(2, 4))).reshape(len(x), -1)


@dataclass(frozen=True)
class Find:
    state: str
    positions: int = 0
    candidates: int = 0
    location: tuple | None = None
    title: str | None = None
    score: float | None = None
    other_upper: float | None = None
    origin: int | None = None

    def record(self):
        return asdict(self)


class Index:
    def __init__(self, names, pixels):
        if (
            not len(names)
            or pixels.shape != (len(names), H, W)
            or pixels.dtype != np.uint8
        ):
            raise ValueError("Use the inner luminance plane of each printed cell")
        self.names = tuple(names)
        self.full = unit(pixels)
        self.small = group(self.full)

    @classmethod
    def print(cls, book):
        from equisymbol.open_inscription import insert

        forms = []
        kn = []
        for name, picture in book.plates():
            try:
                cell = insert("@", picture).cells[0].original()
            except ValueError as err:
                if "blank" not in str(err):
                    raise
                continue
            if cell.size != (W, H + 8):
                raise ValueError("Mismatched conversation font size")
            forms.append(np.asarray(sn.grey(cell))[4 : 4 + H])
            kn.append(name)
        return cls(kn, np.stack(forms))

    @property
    def array_bytes(self):
        return self.full.nbytes + self.small.nbytes

    def retained(self, full):
        """Batch to avoid a dense photograph-by-atlas score allocation."""
        sums = group(full)
        indices = []
        count = 0
        for i in range(0, len(full), 128):
            bound = sums[i : i + 128] @ self.small.T
            p, j = np.nonzero(bound >= SAFE)
            count += len(j)
            if count > MAX_SURVIVORS:
                return None
            indices.append(np.stack([p + i, j], axis=1))
        return np.concatenate(indices)

    def search(self, image):
        inputs = proposals(image)
        if inputs is None:
            return Find("bounds")
        n, centres, windows = inputs
        if windows is None:
            return Find("overfull" if n else "empty", n)
        q = unit(windows)
        indices = self.retained(q)
        if indices is None:
            return Find("capacity", n)
        count = len(indices)
        if not count:
            return Find("pruned", n)
        scores = []
        for j in range(0, count, 256):
            p, t = indices[j : j + 256].T
            scores.append(np.einsum("ij,ij->i", q[p], self.full[t]))
        raw = np.clip(np.concatenate(scores), 0.0, 1.0)
        first = int(raw.argmax())
        p, i = map(int, indices[first])
        score = float(raw[first])
        name = self.names[i]
        other = max(
            [FLOOR]
            + [
                float(val)
                for val, j in zip(raw, indices[:, 1], strict=True)
                if self.names[j] != name
            ]
        )
        state = (
            "weak"
            if score < MINIMUM
            else ("ambiguous" if score - other < GAP else "unique")
        )
        return Find(
            state,
            n,
            count,
            tuple(map(int, centres[p])),
            name if state == "unique" else None,
            score,
            other,
            i,
        )


@dataclass(frozen=True)
class Address:
    x: int
    y: int
    cosine: float
    rival_bound: float
    source: str = "ink"

    @property
    def accepted(self):
        return self.cosine >= MINIMUM and self.cosine - self.rival_bound >= GAP


def point(image, outcome):
    """Use the actual received crop, never the matched thumbnail."""
    from . import subject, fovea

    if outcome.title is None:
        return None
    x, y = outcome.location
    where = Address(x, y, outcome.score, outcome.other_upper)
    if not where.accepted:
        raise ValueError("Insufficient separation")
    box, patch = fovea.extract(image, x, y)
    optical = sn.Reading(
        outcome.title, where.cosine, where.rival_bound, False, x, y, outcome.candidates
    )
    return subject.Point(where, box, patch, optical)


class Global:
    def __init__(self, local, index):
        self.local = local
        self.index = index

    def read(self, photograph, *, identify=True):
        if identify:
            found = point(photograph, self.index.search(photograph))
            if found is not None:
                return found
        return self.local.read(photograph, identify=identify)
