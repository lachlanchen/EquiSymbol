"""One full categorical prediction per assigned slot. Reuse the logit scratch."""

import torch
import torch.nn.functional as F
from research.stream_reading_loss import _legal
from radial.stream_codec import LIMIT
from radial.stream_expansion import MODES, SHARED, WIDTH, Rows


class Soft(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, rows, bias, targets):
        count = len(states)
        if (
            count == 0
            or states.ndim != 2
            or not states.is_cuda
            or targets.shape != (count,)
            or count * LIMIT >= 2**31
            or rows.shape[0] != LIMIT
        ):
            raise ValueError("Expected a nonempty, bounded accelerator batch")
        logits = F.linear(states, rows, bias)
        assert logits.is_contiguous()
        losses = torch.empty(count, device=states.device, dtype=torch.float32)
        hits = torch.empty(count, device=states.device, dtype=torch.int32)
        denom = torch.tensor(count, device=states.device, dtype=torch.float32)
        _legal[(count,)](logits, targets.contiguous(), losses, hits, denom, LIMIT, 4096, num_warps=8)
        ctx.save_for_backward(states, rows, logits)
        correct = hits.sum()
        ctx.mark_non_differentiable(correct)
        return losses.mean(), correct

    @staticmethod
    def backward(ctx, delta, _acc):
        x, w, g = ctx.saved_tensors
        dx = (g @ w).mul_(delta) if ctx.needs_input_grad[0] else None
        dw = (g.T @ x).mul_(delta) if ctx.needs_input_grad[1] else None
        db = (g.sum(0, dtype=torch.float32) * delta).to(w.dtype) if ctx.needs_input_grad[2] else None
        return dx, dw, db, None


def categorical(parts, truth, fused):
    if fused:
        x, w, b = parts
        dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
        return Soft.apply(x.to(dtype), w.to(dtype), None if b is None else b.to(dtype), truth)
    scores = F.linear(*parts)
    return F.cross_entropy(scores.float(), truth), scores.argmax(-1).eq(truth).sum()


def objective(net, images, present, valid, targets, key, fused=False):
    counts = targets.gt(0).sum(-1)
    label = counts.masked_fill(~valid, -100)
    active = (targets.gt(0) & valid[..., None]).flatten().nonzero().flatten()
    gold = targets.flatten().index_select(0, active).long() - 1
    n, h = net.geometry(images, present)
    n = n.float()
    c = F.cross_entropy(n.flatten(0, 1), label.flatten(), reduction="sum")
    acc = (n.argmax(-1) == label).sum()
    x = net.active(h, active)
    if len(gold):
        term, correct = categorical(net.rows.linear(x, key), gold, fused)
    else:
        term = x.sum() * 0.0
        correct = torch.zeros((), device=x.device, dtype=torch.long)
    total = valid.sum()
    stats = torch.stack(
        (total, c.detach(), acc, torch.full_like(total, len(gold)), term.detach() * len(gold), correct)
    )
    return 0.5 * c / total.clamp_min(1) + term, stats


def fixture(device):
    """Compare fused and full autograd for all three heads, ties and the last legal row."""
    check = {}
    for mode in MODES:
        model = Rows(mode).to(device)
        x = torch.randn(87, WIDTH, device=device)
        x[0].zero_()
        x.requires_grad_(True)
        ell = torch.randint(LIMIT, (87,), device=device)
        ell[0] = 0
        ell[1] = LIMIT - 1
        d = F.normalize(torch.randn(LIMIT, SHARED, device=device)) if mode == "tied" else None

        def call(fast):
            loss, hits = categorical(model.linear(x, d), ell, fast)
            return float(loss.detach()), int(hits), torch.autograd.grad(loss, (x, *model.parameters()))

        v, c, g = call(True)
        w, k, h = call(False)
        assert c == k and abs(v - w) < 1e-5
        for u, t in zip(g, h, strict=True):
            torch.testing.assert_close(u, t, rtol=1e-4, atol=2e-6)
        check[mode] = dict(
            max_abs=max(float((u - t).abs().max()) for u, t in zip(g, h, strict=True)),
            nats=abs(v - w),
            correct=c,
        )
    return check
