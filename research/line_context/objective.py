"""Use a second printing to distinguish seen glyphs from seen occurrences.

The loss below mirrors line_eye.objective through its supervised terms, including the
normalizations. Equivalence of values and gradients is tested on both uncovered and
partly covered inputs.
"""

from hashlib import sha256
import numpy as np
import torch
from torch.nn import functional as F
from radial.ilm.line_net import STRIDE, DIGITS, RADIX
from research.line_eye.objective import Student, mean_among, prepare


class Rotation:
    """Move all non-blank sites in each identity by one common random offset."""

    def __init__(self, labels):
        if labels.ndim != 2 or labels.dtype.kind not in "iu" or labels.min() < 0:
            raise ValueError("Expected nonnegative integer lines")
        self.shape = labels.shape
        self.flat = labels.ravel().astype(np.int32)
        chosen = np.flatnonzero(self.flat > 1)
        if not len(chosen):
            raise ValueError("No ink")
        self.ordered = chosen[np.argsort(self.flat[chosen], kind="stable")]
        self.ids = self.flat[self.ordered]
        self.n = np.bincount(self.ids)
        self.base = self.n.cumsum() - self.n
        self.local = np.arange(len(chosen)) - self.base[self.ids]

    def map(self, shifts):
        if (
            shifts.shape != self.n.shape
            or shifts.dtype.kind not in "iu"
            or (shifts < 0).any()
            or (shifts >= np.maximum(1, self.n)).any()
        ):
            raise ValueError("Nonexistent shift")
        pos = self.base[self.ids] + (self.local + shifts[self.ids]) % self.n[self.ids]
        # Full permutation and identity check before exposing addresses to training.
        assert (np.bincount(pos, minlength=len(self.ordered)) == 1).all()
        assert np.array_equal(self.ids, self.ids[pos])
        result = np.arange(self.flat.size, dtype=np.int32)
        result[self.ordered] = self.ordered[pos]
        return result.reshape(self.shape)

    def epoch(self, seed):
        shifts = np.random.Generator(np.random.PCG64(seed)).integers(0, np.maximum(1, self.n))
        moved = self.map(shifts)
        fixed = int(self.n[shifts == 0].sum())
        assert (moved.ravel()[self.ordered] == self.ordered).sum() == fixed
        return moved, dict(
            groups=int((self.n > 0).sum()),
            singletons=int((self.n == 1).sum()),
            sites=len(self.ordered),
            unchanged=fixed,
            shifts=sha256(shifts.tobytes()).hexdigest(),
            mapping=sha256(moved.tobytes()).hexdigest(),
        )


def alternate(i, epoch):
    return (i + epoch) % 4 != 0


class Matched(Student):
    def __init__(self, parent):
        super().__init__("symbol")
        self.reader.load_state_dict(parent.state_dict(), strict=True)
        self.train().requires_grad_(True)

    def forward(self, raw, labels, points, rng, book, teacher=None):
        b, _, w = raw.shape
        im, cx, wd, hide = prepare(raw, labels, points, rng)
        q, h = self.reader(im)
        q = q.float()
        a, j = torch.nonzero(labels, as_tuple=True)
        x = cx[a, j] / STRIDE
        f = x.long()
        valid = ~hide[a, j]
        y = labels[a, j].long() - 1
        # Sparse heat map. A hidden center is omitted from the detection loss.
        truth = torch.zeros((b, w // STRIDE), device=q.device, dtype=q.dtype)
        truth[a, f] = 1
        weight = 1.0 - 0.85 * F.max_pool1d(truth[:, None], 3, stride=1, padding=1).squeeze(1)
        weight[a, f] = valid.float()
        logits = q[..., 0]
        p = logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
        score = (weight * (truth - p).square() * ce).sum() / valid.sum().clamp(min=1)
        at = q[a, f]
        expected = torch.stack((x - f - 0.5, (wd[a, j] / 16).log()), -1)
        error = F.smooth_l1_loss(at[:, 1:3], expected, beta=0.15, reduction="none")
        box = mean_among(error[:, 0] + 2 * error[:, 1], valid)
        blank = y == 0
        gap = mean_among(
            F.binary_cross_entropy_with_logits(at[:, 3], blank.float(), reduction="none"), valid
        )
        z = h[a, f]
        choices = self.reader.classify(z).float()
        v = choices.view(-1, DIGITS, RADIX)
        indexes = book[y]
        per = (
            F.cross_entropy(v.flatten(0, 1), indexes.flatten(), reduction="none")
            .reshape(-1, DIGITS)
            .mean(-1)
        )
        success = (v.argmax(-1) == indexes).all(-1)
        ids = mean_among(per, valid)
        target = masked = observed = ids.new_zeros(())
        if teacher is not None:
            cost = 1 - F.cosine_similarity(z.float(), teacher[a, j].float(), dim=1)
            masked = mean_among(cost, ~valid)
            observed = mean_among(cost, valid & ~blank)
            target = 0.25 * (masked + observed)
        loss = score + box + gap * 0.5 + ids + target
        with torch.no_grad():
            slots = valid.float().sum()
            withheld = (~valid).float().sum()
            hits = (success & valid).float().sum()
            gaps = (((at[:, 3] > 0) == blank) & valid).float().sum()
            stats = torch.stack(
                [loss, score, box, gap, ids, target, masked, observed, slots, withheld, hits, gaps]
            )
        return loss, stats
