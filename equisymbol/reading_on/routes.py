"""Select a line of evidence or a concrete quotation from pictured documents.

Scores are exported before reduction. Keeping the first and last endpoint
and a common length preference suffices to reconstruct every joint route.
"""

from dataclasses import dataclass
import math
import numpy as np
import torch

from . import canvas as cv, navigation as nav


@dataclass(frozen=True)
class Scores:
    value: np.ndarray
    left: np.ndarray
    right: np.ndarray
    preference: np.ndarray
    sizes: np.ndarray

    def check(self):
        n = len(self.value)
        if not (
            n
            and self.sizes.shape == self.value.shape == (n,)
            and self.left.shape == self.right.shape
            and self.left.ndim == 2
            and self.left.shape[0] == n
            and self.sizes.min() > 0
            and self.sizes.max() <= self.left.shape[1]
            and self.sizes.dtype.kind in "iu"
            and self.preference.shape == (nav.LIMIT,)
            and all(
                np.isfinite(v).all()
                for v in (self.left, self.right, self.value, self.preference)
            )
        ):
            raise ValueError("Invalid navigation scores")


def select(scores):
    """Find both maxima under the training law, over all windows of one question."""
    scores.check()
    value = scores.value.astype(np.float64)
    best = int(np.argmax(value))
    parent = value - value[best]
    parent -= math.log(float(np.exp(parent).sum()))
    bias = scores.preference.astype(np.float64)
    # Keep at most 32 windows of candidate masses in memory.
    address = None
    second = -math.inf
    for i in range(0, len(value), 32):
        sizes = scores.sizes[i : i + 32]
        width = int(sizes.max())
        start = np.arange(width)[:, None]
        last = start + np.arange(len(bias))
        a = scores.left[i : i + len(sizes), :width].astype(np.float64)
        b = scores.right[i : i + len(sizes), :width].astype(np.float64)
        energy = a[:, :, None] + b[:, np.minimum(last, width - 1)] + bias
        mask = last >= sizes[:, None, None]
        energy[mask] = -np.inf
        legal = energy.reshape(len(sizes), -1)
        route = np.argmax(legal, axis=1)
        shifted = legal - legal[np.arange(len(sizes)), route][:, None]
        peak = parent[i : i + len(sizes)] - np.log(np.exp(shifted).sum(1))
        for j, (pos, mass) in enumerate(zip(route, peak, strict=True)):
            u, v = divmod(int(pos), len(bias))
            if address is None or mass > address[0]:
                if address is not None:
                    second = max(second, address[0])
                address = float(mass), i + j, u, u + v + 1
            else:
                second = max(second, float(mass))
    score, k, start, end = address
    assert 0 <= start < end <= scores.sizes[k] and end - start <= nav.LIMIT
    return dict(
        evidence=best,
        window=k,
        start=start,
        end=end,
        log_window=float(parent[best]),
        log_selected=float(parent[k]),
        log_joint=score,
        log_other=second if len(parent) > 1 else None,
    )


@torch.inference_mode()
def read(room, model, windows, question, *, batch=32):
    """Windows and question are packed ink, 128 bytes per mark. No character codes."""
    if not windows or not 0 < len(question) <= 80 * 128 or not 1 <= batch <= 64:
        raise ValueError("Supply a short question and at least one page")
    sizes = np.asarray([len(p) // 128 for p in windows], dtype=np.int32)
    if sizes.min() < 1 or sizes.max() > 224:
        raise ValueError("Maximum of 224 marks in a window")
    answers = room.extend((p, question) for p in windows)
    ids, basis, _ = answers
    # Sort only to avoid needless padding, then put all scores back in source order.
    order = np.argsort(sizes, kind="stable")
    peak = int(sizes.max())
    chunks = []
    for k in range(0, len(ids), batch):
        rows = order[k : k + batch]
        x, n, q = cv.inputs([ids[i] for i in rows], room.device)
        choice, left, right, _ = model(basis, x, n, q, peak)
        chunks.append(torch.cat([choice[:, None], left, right], dim=1))
    complete = torch.cat(chunks).cpu().numpy()[np.argsort(order)]
    scores = Scores(
        complete[:, 0],
        complete[:, 1 : peak + 1],
        complete[:, peak + 1 :],
        model.length.detach().cpu().numpy().copy(),
        sizes,
    )
    return select(scores), scores
