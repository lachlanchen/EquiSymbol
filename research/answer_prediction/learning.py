"""Supervised answer prediction with intact moving targets and matched controls."""

from __future__ import annotations
from copy import deepcopy
import torch
from torch import nn

from equisymbol.answer_prediction import AnswerPredictor, MODES, compare, parts, pictures
from radial.stream_image_pointer import INTERVAL
from research.train_stream_parallel import objective

SEED = 8_127_201
DECAY = 0.996
SCALE = 10.0
FACTOR = 0.25
BLOCK = 4
RATE = 0.0007


def mask(page, step, seed=SEED):
    """Mask uniformly sampled reading blocks, independently of all supervision."""
    b, t = page.source.shape
    device = page.sizes.device
    rand = torch.Generator(device=device).manual_seed(seed * 2**20 + step)
    query, valid = parts(page)
    rows = torch.rand((b, 1), generator=rand, device=device) < 0.25
    sample = torch.rand((b, (t + BLOCK - 1) // BLOCK), generator=rand, device=device) < 0.25
    block = (torch.arange(t, device=device) - page.sizes[:, :1]).clamp_min(0).long() // BLOCK
    cover = rows & sample.gather(1, block) & valid & ~query
    layout = torch.cat(
        (page.layout[..., :8], page.layout[..., 8:].masked_fill(rows.unsqueeze(-1), 0)), -1
    )
    return page._replace(source=page.source.masked_fill(cover, 0), layout=layout), cover


def endpoints(page, labels, displaced=False):
    """Set membership so alternative valid intervals cannot double-count a shared endpoint."""
    present = labels >= 0
    a = labels.long().clamp_min(0) // INTERVAL
    z = a + labels.long().clamp_min(0) % INTERVAL
    pair = torch.stack((a, z), 1)
    lo = page.sizes[:, :1, None].long()
    length = page.sizes[:, 1:, None].long()
    torch._assert_async(
        (((pair >= lo) & (pair < lo + length)) | ~present[:, None]).all(), "Bad interval"
    )
    torch._assert_async(present.any(-1).all(), "Empty supervision")
    if displaced:
        pair = lo + (pair - lo + length // 2) % length
    target = torch.zeros(len(labels), 2, page.source.size(1), dtype=torch.int32, device=labels.device)
    target.scatter_add_(2, pair, present.int()[:, None].expand_as(pair))
    return target > 0


def predict_loss(prediction, target, page, labels, displaced):
    query, live = parts(page)
    passage = live & ~query
    logits = SCALE * compare(prediction, target).transpose(1, 2)
    logits = logits.masked_fill(~passage[:, None], -torch.inf)
    right = endpoints(page, labels, displaced)
    nll = logits.logsumexp(-1) - logits.masked_fill(~right, -torch.inf).logsumexp(-1)
    with torch.no_grad():
        actual = endpoints(page, labels) if displaced else right
        selected = logits.argmax(-1, keepdim=True)
        matched = actual.gather(2, selected)
        gap = (
            logits.masked_fill(~actual, -torch.inf).amax(-1)
            - logits.masked_fill(actual, -torch.inf).amax(-1)
        ).nan_to_num(nan=0, posinf=0, neginf=0)
        # Normalized unit vector variance about the average prediction.
        spread = 1 - prediction.float().mean(0).square().sum(-1)
        centroid = (target * passage[:, :, None, None]).sum(1) / page.sizes[:, 1, None, None]
        dispersion = 1 - centroid.square().sum(-1)
        stats = torch.stack(
            (nll.sum(), matched.sum(), gap.sum(), spread.sum() * len(labels), dispersion.sum())
        ).double()
    return nll.mean(), stats


class Learner(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.teacher = deepcopy(model.local).eval().requires_grad_(False)

    @torch.no_grad()
    def update_average(self):
        torch._foreach_lerp_(
            list(self.teacher.parameters()), list(self.model.local.parameters()), 1 - DECAY
        )

    @torch.no_grad()
    def intact(self, page, bank, paired):
        query, live = parts(page)
        ink = pictures(page, bank).masked_fill(query.unsqueeze(-1), 0.0)
        _, keys = self.teacher(ink, query, live)
        keys = keys.masked_fill((query | ~live)[:, :, None, None], 0.0)
        if paired:
            torch._assert_async((page.sizes[::2] == page.sizes[1::2]).all(), "Misaligned views")
            keys = keys.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
        return keys

    def forward(self, batch, mode, step):
        page, bank, labels, paired = batch
        partial, hidden = mask(page, step)
        predicted, directions = self.model.fields(partial, bank)
        main, base = objective(predicted, labels, paired, True)
        target = self.intact(page, bank, paired)
        extra, metrics = predict_loss(directions, target, page, labels, mode == "displaced")
        if mode not in MODES:
            raise ValueError("Unregistered visual objective")
        total = main + (0 if mode == "direct" else FACTOR) * extra
        counts = torch.stack((hidden.sum(), page.sizes[:, 1].sum())).double()
        return total, torch.cat((base.detach(), metrics, counts))


def prepare(device, eye):
    torch.manual_seed(SEED)
    model = AnswerPredictor()
    model.local.eye.load_state_dict(eye, strict=True)
    learner = Learner(model).to(device)
    params = list(model.parameters())
    groups = [
        dict(params=[w for w in params if (w.ndim >= 2) == flag], weight_decay=0.1 if flag else 0.0)
        for flag in (False, True)
    ]
    opt = torch.optim.AdamW(
        groups, lr=RATE, betas=(0.9, 0.95), fused=torch.device(device).type == "cuda"
    )
    return learner, opt


def update(net, opt, batch, mode, step, total):
    import math

    # Warm up for 1,000 updates and finish at one twentieth of peak.
    rate = RATE * (
        step / 1000
        if step <= 1000
        else 0.05 + 0.475 * (1 + math.cos(math.pi * (step - 1000) / (total - 1000)))
    )
    for group in opt.param_groups:
        group["lr"] = rate
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch[1].is_cuda):
        loss, stats = net(batch, mode, step)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.model.parameters(), 1.0, foreach=True)
    record = torch.cat((stats, torch.stack((norm, loss.detach())).double()))
    torch._assert_async(torch.isfinite(record).all(), "Invalid update")
    opt.step()
    net.update_average()
    return record
