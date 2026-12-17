"""Calibrate reductions in the subspace that precedes post-normalization."""

from __future__ import annotations

import torch


def centered(z):
    return z - z.mean(dim=-1, keepdim=True)


class Moments:
    """Double precision accumulation including a final intercept."""

    def __init__(self, width, device):
        self.cross = torch.zeros((width + 1, width + 1), device=device, dtype=torch.float64)

    def add(self, x, z, eps, active):
        valid = active.reshape(-1, 1)
        a = x.double().flatten(0, -2)
        a = torch.cat([a, torch.ones_like(a[:, :1])], dim=1)
        weight = valid / (centered(z.double().flatten(0, -2)).square().mean(-1, keepdim=True) + eps)
        self.cross.addmm_(a.T, a * weight)

    def covariance(self):
        g = self.cross / self.cross[-1, -1]
        mu = g[-1, :-1]
        h = g[:-1, :-1] - torch.outer(mu, mu)
        return mu, (h + h.T) * 0.5


def solve(weight, bias, mu, cov, width, count):
    """Return shared indices plus mean and projected output maps."""
    w = weight.double()
    assert w.shape[1] == mu.numel() and cov.shape == (mu.numel(), mu.numel())
    groups, remainder = divmod(mu.numel(), width)
    if remainder or not 0 < count < groups:
        raise ValueError("Incompatible reduction")
    pw = centered(w.T).T
    if width == 1:
        values = pw.square().sum(0) * cov.diag()
    else:
        parts = cov.view(groups, width, groups, width).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
        blocks = pw.T.reshape(groups, width, w.shape[0])
        values = ((parts @ blocks) * blocks).sum((1, 2))
    order = torch.argsort(values, descending=True, stable=True)
    retained = order[:count].sort().values
    idx = torch.arange(w.shape[1], device=w.device).view(groups, width)
    j = idx[retained].flatten()
    d = idx[order[count:].sort().values].flatten()
    jj = cov[j][:, j]
    jd = cov[j][:, d]
    dd = cov[d][:, d]
    regularizer = (jj.diag().mean() * 1e-3).clamp_min(1e-12)
    operator = jj + regularizer * torch.eye(len(j), device=w.device, dtype=w.dtype)
    target = jd @ pw[:, d].T
    delta = torch.linalg.solve(operator, target).T
    mean_bias = bias.double() + w[:, d] @ mu[d]
    maps = {"mean": (w[:, j], mean_bias), "project": (w[:, j] + delta, mean_bias - delta @ mu[j])}
    pd = pw[:, d]
    err = (pd * (pd @ dd)).sum()
    defect = (operator @ delta.T - target).norm() / target.norm().clamp_min(1e-20)
    correction = centered(delta.T).T
    err_after = err + ((correction @ jj - 2 * target.T) * correction).sum()
    penalty = regularizer * delta.square().sum()
    assert float(defect) < 1e-8 and float(err_after + penalty) <= float(err) + 1e-9
    return (
        j,
        maps,
        dict(
            group_width=width,
            retained=retained.tolist(),
            ridge=float(regularizer),
            mean_error=float(err),
            project_error=float(err_after),
            penalty=float(penalty),
            normal_equation_residual=float(defect),
            column_mean_drift=float(delta.mean(0).abs().max()),
        ),
    )


def branches(net):
    for i, layer in enumerate(net.layers):
        for name, norm in (("out", "norm"), ("down", "norm2")):
            yield f"layers.{i}.{name}", getattr(layer, name), getattr(layer, norm)


class Local:
    """Observe the input to each projection, then its true residual sum."""

    def __init__(self, model):
        self.hooks = []
        self.activations = {}
        for key, layer, norm in branches(model):
            self.hooks.append(layer.register_forward_pre_hook(self.x(key)))
            self.hooks.append(norm.register_forward_pre_hook(self.z(key)))

    def x(self, key):
        def capture(_, inputs):
            self.activations[key] = [inputs[0]]

        return capture

    def z(self, key):
        def capture(_, inputs):
            self.activations[key].append(inputs[0])

        return capture

    def close(self):
        for h in self.hooks:
            h.remove()
        self.activations.clear()


def transplant(source, students, key, keep, maps):
    """Slice Q/K/V or GELU components before replacing the output map."""
    _, index, which = key.split(".")
    base = source.layers[int(index)]
    incoming = "qkv" if which == "out" else "up"
    rows = keep
    if incoming == "qkv":
        rows = torch.cat([keep + i * base.out.in_features for i in range(3)])
    start = getattr(base, incoming)
    for arm, net in students.items():
        layer = net.layers[int(index)]
        target = getattr(layer, incoming)
        target.weight.copy_(start.weight[rows])
        target.bias.copy_(start.bias[rows])
        target = getattr(layer, which)
        w, b = maps[arm]
        target.weight.copy_(w)
        target.bias.copy_(b)


def post_error(projection, norm, x, z, active, j, approx):
    """Check the bound and actual error at a fixed teacher input.

    Compare the same double-precision normalization on each side. Construct
    the changed pre-activation from the true observed z and update difference.
    """
    from torch.nn.functional import linear

    a = x.double()
    z = z.double()
    original = linear(a, projection.weight.double(), projection.bias.double())
    eps = norm.eps
    gamma = norm.weight.double()
    u = centered(z)
    r = u.square().mean(-1, keepdim=True) + eps
    before = u * r.rsqrt()
    scores = []
    for item in approx:
        new = linear(a[:, :, j], item.weight.double(), item.bias.double())
        change = centered(new - original)
        v = u + change
        after = v * (v.square().mean(-1, keepdim=True) + eps).rsqrt()
        err = ((after - before) * gamma).square().sum(-1)
        upper = 4 * gamma.abs().max().square() * change.square().sum(-1) / r.squeeze(-1)
        scores.extend(
            ((err * active).sum(), (upper * active).sum(), ((err > upper + 1e-8) & active).sum())
        )
    return torch.stack(scores)
