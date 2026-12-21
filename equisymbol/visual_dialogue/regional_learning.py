"""Four matched fits of a spatial predictor. All photographs receive equal weight."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, cos, ceil
from hashlib import sha256
import numpy as np
import torch
import torch.nn.functional as F
from . import regional_evidence as e, answer_region as r

BATCH, EPOCHS, SEED = 32, 14, 1200435


def best(positive, negative):
    """Largest optimal set, exact price and total union. All comparisons are integer."""
    a, b = map(np.asarray, (positive, negative))
    if (
        a.shape != b.shape
        or a.dtype.kind not in "iu"
        or b.dtype.kind not in "iu"
        or a.size > r.BUDGET
        or not a.size
    ):
        raise ValueError("Supply aligned integer counts")
    if min(int(a.min()), int(b.min())) < 0 or max(int(a.max()), int(b.max())) > 2**31:
        raise ValueError("Out of range")
    a, b = a.astype(np.int64), b.astype(np.int64)
    total = int(a.sum())
    # Both factors below fit in 31 bits for every vectorised cross-product.
    if not total or total + int(b.sum()) > 2**31:
        raise ValueError("Missing or excessive target area")
    p, q = 0, 1
    for steps in range(1, a.size + 2):
        chosen = a * q >= b * p
        i, u = int(a[chosen].sum()), total + int(b[chosen].sum())
        if i * q == p * u:
            return chosen, i, u, steps
        if i * q < p * u:
            raise ArithmeticError("Nonmonotone ratio")
        p, q = i, u
    raise ArithmeticError("More price increases than cells")


def targets(y, size):
    a = e.geometry(size, y.shape)
    if not np.isfinite(y).all() or not ((y >= 0) & (y <= 1)).all():
        raise ValueError("Invalid training occupancy")
    fg = np.rint(y * a).astype(np.int64)
    if not np.array_equal(y, fg / a):
        raise ValueError("Cannot recover integer occupancy")
    bg = a - fg
    _, i, u, steps = best(fg, bg)
    return fg, bg, i, u, steps


@dataclass
class Data:
    signal: torch.Tensor
    pos: torch.Tensor
    valid: torch.Tensor
    matrices: torch.Tensor
    index: torch.Tensor
    labels: torch.Tensor
    price: torch.Tensor

    @classmethod
    def collect(cls, rows, examples, dev, stats):
        n, k = len(rows), r.BUDGET
        signal = torch.zeros((n, k, r.HEADS), device=dev, dtype=torch.float16)
        pos = np.zeros((n, k, 5), np.float32)
        valid = np.zeros((n, k, 1), np.float32)
        index = np.zeros(n, np.int64)
        labels = np.zeros((n, k, 2), np.float32)
        levels = np.empty((n, 3), np.int64)
        all_grids = {}
        for i, (row, (x, y)) in enumerate(zip(rows, examples, strict=True)):
            hw = tuple(row["grid"])
            m = y.size
            if (
                x.shape != (2, m, r.HEADS)
                or x.dtype != np.float16
                or y.shape != hw
                or m > k
            ):
                raise ValueError("Grid and recording must agree")
            signal[i, :m].copy_(torch.from_numpy(x[1].copy()))
            fg, bg, p, q, steps = targets(y, row["size"])
            levels[i] = p, q, steps
            index[i] = all_grids.setdefault(hw, len(all_grids))
            valid[i, :m] = 1
            labels[i, :m] = np.stack((fg.ravel(), bg.ravel()), -1)
            pos[i, :m] = r.position(hw).reshape(m, 5)
        price = levels[:, 0] / levels[:, 1]
        mats = np.stack([e.neighbours(g, k) for g in all_grids])
        stats.update(
            grid_types=len(mats),
            label_sha256=sha256(levels.astype("<i8").tobytes()).hexdigest(),
            price_percentiles=np.percentile(
                price, [0, 5, 25, 50, 75, 95, 100]
            ).tolist(),
            mean_price=float(price.mean()),
            max_iterations=int(max(levels[:, 2])),
        )
        return cls(
            signal,
            *(
                torch.as_tensor(v, device=dev)
                for v in (
                    pos,
                    valid,
                    mats,
                    index,
                    labels,
                    price.astype(np.float32)[:, None],
                )
            ),
        )

    def moments(self):
        # Padded cells are zero. Accumulate valid raw first and second sums.
        pair = torch.zeros(2, r.HEADS, device=self.signal.device, dtype=torch.float64)
        for items in self.signal.split(16):
            z = items.double()
            pair[0] += z.sum((0, 1))
            pair[1] += z.square().sum((0, 1))
        mean, ms = (pair / self.valid.sum()).unbind()
        sd = (ms - mean.square()).clamp_min(1e-6).sqrt()
        if not torch.isfinite(sd).all():
            raise ValueError("Nonfinite moments")
        return mean.float(), sd.float()

    def weights(self, cost):
        pos, neg = self.labels.unbind(-1)
        if cost:
            neg = neg * self.price
        z = (pos + neg).sum(-1, keepdim=True)
        return torch.stack((pos / z, neg / z), dim=-1)

    def inputs(self, idx):
        return (
            self.signal.index_select(0, idx),
            self.pos.index_select(0, idx),
            self.valid.index_select(0, idx),
            self.matrices.index_select(0, self.index.index_select(0, idx)),
        )


def objective(z, weights):
    a, b = weights.unbind(-1)
    return (a * F.softplus(-z) + b * F.softplus(z)).sum(-1)


def rate(i, total):
    if i <= 120:
        return 0.0015 * i / 120
    return 0.00005 + 0.5 * (0.0015 - 0.00005) * (
        1 + cos(pi * (i - 120) / (total - 120))
    )


def train(data, mode, moments, report=None, epochs=EPOCHS):
    if mode not in e.MODES:
        raise ValueError("Unknown treatment")
    dev = data.signal.device
    n = len(data.signal)
    torch.manual_seed(SEED)
    net = e.Field(mode.startswith("relative"))
    init = sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()
    net = net.to(dev)
    if not net.relative:
        net.mean.copy_(moments[0])
        net.scale.copy_(moments[1])
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.0015,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        fused=dev.type == "cuda",
    )
    labels = data.weights(mode.endswith("_cost"))
    rng = np.random.default_rng(SEED)
    batch = ceil(n / BATCH)
    total = batch * epochs
    order = sha256()
    mask = torch.arange(batch * BATCH, device=dev) < n
    masks = mask.reshape(batch, BATCH)
    receipts = []
    for epoch in range(epochs):
        take = rng.permutation(n)
        order.update(take.astype("<i8").tobytes())
        selected = torch.tensor(np.resize(take, batch * BATCH), device=dev).view(
            batch, BATCH
        )
        log = torch.empty((batch, 2), device=dev)
        for j, (idx, valid) in enumerate(zip(selected, masks, strict=True)):
            i = epoch * batch + j + 1
            current = rate(i, total)
            opt.param_groups[0]["lr"] = current
            opt.zero_grad(set_to_none=True)
            z = net(*data.inputs(idx))
            mass = (objective(z, labels.index_select(0, idx)) * valid).sum()
            loss = mass / valid.sum()
            loss.backward()
            log[j, 0] = mass.detach()
            log[j, 1] = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        items = log.detach().cpu().numpy()
        if not np.isfinite(items).all():
            raise ArithmeticError("Non-finite optimisation")
        info = dict(
            epoch=epoch + 1,
            updates=i,
            lr=current,
            loss=float(items[:, 0].sum(dtype=np.float64) / n),
            gradient_max=float(items[:, 1].max()),
            clipped=int((items[:, 1] > 1).sum()),
        )
        if report:
            report(mode, info)
        receipts.append(info)
    return net.eval().cpu(), dict(
        initial=init,
        order=order.hexdigest(),
        epochs=receipts,
        parameters=sum(p.numel() for p in net.parameters()),
        updates=total,
    )
