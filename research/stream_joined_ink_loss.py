"""Full categorical training with two trainable similarity multipliers."""

from contextlib import nullcontext
import torch
from torch.nn import functional as F
from research.stream_reading_loss import _Projected
from radial.stream_joined_ink import Fusion, HIDDEN, OBSERVED, EVIDENCE


class _Combined(_Projected):
    """The keys stay fixed. All columns on the observation side are differentiable."""

    @staticmethod
    def backward(ctx, d, _hits):
        x, k, g = ctx.saved_tensors
        dx = g @ k
        dw = g.T @ x[:, :HIDDEN]
        db = g.sum(0, dtype=torch.float32)
        return (dx.mul_(d), F.pad(dw.mul_(d), (0, EVIDENCE - HIDDEN)), (db * d).to(k.dtype), None, None)


def objective(layer, z, bank, gold, fused=True):
    if (
        z.ndim != 2
        or z.shape[-1] != EVIDENCE
        or bank.shape != (layer.symbols, EVIDENCE - HIDDEN)
        or bank.requires_grad
        or gold.shape != (len(z),)
    ):
        raise ValueError("The stroke and print keys must both be frozen")
    count = gold.ne(-100).sum().clamp_min(1)
    if fused and z.is_cuda:
        w, b = layer.head.expand()
        keys = torch.cat((w, bank), dim=1)
        loss, hit = _Combined.apply(z.bfloat16(), keys.bfloat16(), b.bfloat16(), gold, count)
    else:
        y = layer.scores(z, bank)
        loss = F.cross_entropy(y.float(), gold, ignore_index=-100, reduction="sum") / count
        hit = y.argmax(-1).eq(gold).sum()
    return loss, torch.stack((loss.detach() * count, hit, count))


def batch_loss(net, batch, keys):
    pieces, valid, alone, target, fingerprint = batch
    with torch.autocast("cuda", torch.bfloat16) if pieces.is_cuda else nullcontext():
        other = net.contextual(alone)
        h = torch.cat((net.contextual(pieces, valid).reshape(-1, HIDDEN), other.reshape(-1, HIDDEN)))
        raw = torch.cat((pieces.reshape(-1, OBSERVED), alone.reshape(-1, OBSERVED)))
        z, c = net.vectors(h, raw)
        loss, summary = objective(net, z, keys, target)
        use = target.ne(-100)
        with torch.no_grad():
            means = torch.cat((c, (c < 0).float(), (c == 0).float()), -1)
            totals = (use[:, None] * means).sum(0)
    return loss, torch.cat((summary, totals)), fingerprint


def probe(device):
    """Include masking, the last legal label, exact ties, and both live coefficients."""
    torch.manual_seed(11719)
    n = 34840
    layer = Fusion(n).to(device)
    with torch.no_grad():
        layer.stroke.weight.normal_(0, 0.005)
        layer.scale.weight.normal_(0, 0.008)
    raw = torch.randn(8, 6, OBSERVED, device=device) * 0.08
    bank = F.normalize(torch.randn(n, EVIDENCE - HIDDEN, device=device))
    gold = torch.randint(n, (48,), device=device)
    gold[-3:] = torch.tensor([0, -100, n - 1], device=device)
    keep = torch.ones(8, 6, dtype=torch.bool, device=device)
    keep[-1, -2] = False
    same = torch.ones(48, 1, device=device)
    same[-3] = 0

    def run(flag):
        with torch.autocast("cuda", torch.bfloat16):
            z, _ = layer.vectors(layer.contextual(raw, keep), raw)
            z = z.view(-1, EVIDENCE) * same
            loss, v = objective(layer, z, bank, gold, flag)
        return v, torch.autograd.grad(loss, tuple(layer.parameters()))

    u, g = run(True)
    v, h = run(False)
    delta = float((u[0] - v[0]).abs() / u[-1])
    assert delta < 1e-4 and torch.equal(u[1:], v[1:]) and int(u[1]) >= 1 and int(u[2]) == 47
    rel = {
        name: float((a - b).norm() / b.norm().clamp_min(1e-8))
        for (name, _), a, b in zip(layer.named_parameters(), g, h, strict=True)
    }
    assert all(torch.isfinite(a).all() for a in g)
    assert max(rel.values()) < 0.02, rel
    for m, a in zip(layer.parameters(), g, strict=True):
        if m is layer.scale.weight:
            assert (a.norm(dim=-1) > 0.0001).all()
        if m is layer.stroke.weight:
            assert a.norm() > 0.0001
    return dict(labels=n, inputs=48, discard=1, top_tie_index=0, loss_error=delta, relative=rel)
