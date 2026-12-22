"""Accumulate moments in double precision without a matrix of history logits."""

import torch


def sym(a):
    return (a + a.T) * 0.5


def covariance(gram, mean):
    return sym(gram) - torch.outer(mean, mean)


def directions(d, device):
    # Fixed probes for independent scalar measurements, unrelated to responses.
    grid = torch.arange(d, device=device, dtype=torch.float64)[:, None] + 1.0
    return (
        torch.cat(
            (
                torch.ones_like(grid),
                torch.sin(grid),
                torch.cos(grid * 7),
                torch.cos(grid**2 / 3.0),
            ),
            dim=1,
        )
        / d**0.5
    )


class Moments:
    def __init__(self, width, actions, device="cpu", chunk=8192):
        self.d = width
        self.chunk = chunk
        self.stored = 0
        self.buffer = []
        self.hist = torch.zeros(actions, dtype=torch.long, device=device)
        self.axis = directions(width, device)
        self.sums = self.axis.new_zeros(1 + 2 * width)
        self.gram = self.axis.new_zeros((2 * width, 2 * width))
        self.direct = self.axis.new_zeros((3, 4))
        self.sites = 0

    def add(self, x, t, w, y):
        if (
            x.ndim != 2
            or x.shape != t.shape
            or x.shape[1] != self.d
            or y.shape != w.shape
            or y.shape != (len(t),)
        ):
            raise ValueError("A weight and action for each writing state")
        self.buffer.append((x, t, w, y))
        self.stored += len(x)
        if self.stored >= self.chunk:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        x, t, w, y = tuple(
            torch.cat(column) for column in zip(*self.buffer, strict=True)
        )
        self.hist.index_add_(0, y, torch.ones_like(y))
        x = x.double()
        d = t.double() - x
        w = w.double()
        if not bool((w > 0).all()):
            raise ValueError("Nonpositive history weight")
        z = torch.cat((x, d), 1)
        self.sums[0] += w.sum()
        self.sums[1:].addmv_(z.T, w)
        self.gram.addmm_(z.T, w[:, None] * z)
        # Evaluate paired energy directly in projections. This does not use
        # matrix entries of the 8192 by 8192 Gram matrix.
        left = x @ self.axis
        right = d @ self.axis
        for row, value in zip(
            self.direct, (left**2, left * right, right**2), strict=True
        ):
            row.add_((value * w[:, None]).sum(0))
        self.sites += len(y)
        self.stored = 0
        self.buffer.clear()

    def close(self):
        self.flush()
        n = self.sums[0]
        d = self.d
        if self.sites != self.hist.sum().item() or n <= 0:
            raise ArithmeticError("Incomplete histories")
        mu = self.sums[1:] / n
        gram = self.gram / n
        error = []
        for direct, block in zip(
            self.direct, (gram[:d, :d], gram[:d, d:], gram[d:, d:]), strict=True
        ):
            alt = (self.axis.T @ block @ self.axis).diag()
            error.append(float(((alt - direct / n).abs() / (1 + alt.abs())).max()))
        centered = covariance(gram, mu)
        if max(error) > 1e-8 or not torch.isfinite(centered).all():
            raise ArithmeticError("Failed moment checks")
        out = {
            "mean": mu,
            "xx": centered[:d, :d].contiguous(),
            "xd": centered[:d, d:].contiguous(),
            "dd": centered[d:, d:].contiguous(),
            "counts": self.hist,
        }
        return out, dict(
            weight=float(n),
            sites=self.sites,
            actions=len(self.hist),
            active=int((self.hist > 0).sum()),
            probe_errors=error,
        )


def score_groups(rows, offsets, pi, axis, limit=8192):
    """Compute both the full group covariance and scalar cross-checks.

    The offsets are group IDs in classifier order. A row can address a
    drawing with any number of events. No text conversion is involved.
    """
    d = rows.shape[1]
    k = int(offsets.max()) + 1
    totals = pi.new_zeros((k, d))
    mass = pi.new_zeros(k)
    mass.index_add_(0, offsets, pi)
    # At most four 8192-vector blocks plus the group sums are needed.
    for i in range(0, len(pi), limit):
        at = slice(i, i + limit)
        totals.index_add_(0, offsets[at], rows[at].double() * pi[at, None])
    if not (mass > 0).all() or abs(float(mass.sum()) - 1) > 1e-10:
        raise ValueError("Incomplete ink paths")
    mean = totals.sum(0)
    moment = pi.new_zeros((d, d))
    for i in range(0, k, limit):
        q = totals[i : i + limit]
        moment.addmm_(q.T, q / mass[i : i + limit, None])
    cov = covariance(moment, mean)
    return cov, dict(
        groups=k,
        trace=float(cov.trace()),
        element_range=[float(mass.min()), float(mass.max())],
        center=(axis.T @ mean).tolist(),
    )


def frame(rows, keys, counts, limit=8192):
    if (
        rows.ndim != 2
        or len(rows) != len(counts)
        or int(counts.sum()) <= 0
        or bool((counts < 0).any())
    ):
        raise ValueError("Positive count distribution required")
    size, d = rows.shape
    axis = directions(d, rows.device)
    pi = 0.5 * (counts.double() / counts.sum() + 1 / size)
    # Scalar reference in classifier order, on CPU, by separate bincounts.
    import numpy as np

    h = torch.cat([r.double() @ axis for r in rows.split(limit)]).cpu().numpy()
    weights = pi.cpu().numpy()
    values = []
    traces = []
    metric = pi.new_zeros((d, d))
    for ids in (*keys, torch.arange(size, device=rows.device)):
        if ids.shape != (size,) or int(ids.min()) < 0 or int(ids.max()) >= size:
            raise ValueError("Invalid group key")
        gram, rec = score_groups(rows, ids, pi, axis, limit)
        g = ids.cpu().numpy()
        mass = np.bincount(g, weights)
        scores = []
        for v in h.T:
            m = np.bincount(g, weights * v) / mass
            scores.append(float(mass @ ((m - weights @ v) ** 2)))
        rec["scalar"] = scores
        val = (axis.T @ gram @ axis).diag().cpu().numpy()
        rec["error"] = float(np.max(np.abs(val - scores) / (1 + np.abs(val))))
        if rec["error"] > 1e-9 or not np.isfinite(val).all():
            raise ArithmeticError("Covariance and direct group scores disagree")
        if traces and rec["trace"] < traces[-1] * (1 - 1e-10):
            raise ArithmeticError("Prefix hierarchy lost directional variance")
        traces.append(rec["trace"])
        values.append(rec)
        metric.add_(gram)
        del gram
    raw = metric.trace().item() / (d * len(values))
    if raw <= 0 or not torch.isfinite(metric).all():
        raise ArithmeticError("No variance")
    metric.div_(raw * len(values))
    metric.diagonal().add_(1e-6)
    return metric, dict(
        levels=values,
        mean_eigenvalue=raw,
        ridge=1e-6,
        diagonal=float(metric.diagonal().mean()),
    )
