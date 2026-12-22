"""Geometry and two contrastive strip losses, all in the common eight-pixel frame."""

import torch
from torch.nn import functional as F
from equisymbol.visual_dialogue import conditional_ink as m


def perturb(grey, colour, paper):
    n = len(grey)
    draws = torch.rand((n, 6), device=grey.device)
    rate = 0.8 + 0.2 * draws[:, 0:1]
    shift = draws[:, 1:3] * (1.0 - rate)
    # The affine transform maps each original point to scale*x+shift.
    a = torch.cat((rate, rate), 1)
    zero = torch.zeros_like(rate)
    linear = torch.stack((torch.cat((rate, zero), 1), torch.cat((zero, rate), 1)), 1)
    bias = (1.0 - a - 2.0 * shift) / a
    transform = torch.cat((linear / rate.square().unsqueeze(1), bias[:, :, None]), -1)

    def resample(x, base):
        where = F.affine_grid(transform, x.shape, align_corners=False)
        return F.grid_sample(
            x.float() - base, where, align_corners=False, padding_mode="zeros"
        )

    v = resample(grey, 127.0)
    chroma = resample(colour, 128.0) + 128.0
    gain = (0.75 + 0.5 * draws[:, 3]) * (1.0 - 2.0 * (draws[:, 4] < 0.08).float())
    luminance = (
        v * gain[:, None, None, None] + 127.0 + 36.0 * (draws[:, 5:6, None, None] - 0.5)
    ).clamp(0, 255)
    return luminance, chroma, rate * paper + shift.repeat(1, 2) * m.SIDE


def target(sites, paper, label, mask):
    lo, hi = paper.chunk(2, 1)
    box = (lo.repeat(1, 2) + label * (hi - lo).repeat(1, 2)) / 8
    left, right = box[:, None].chunk(2, -1)
    center = (left + right) * 0.5
    side = right - left
    score = -0.5 * ((sites - center) / (0.09 * side).clamp(0.5, 3.0)).square().sum(-1)
    return torch.softmax(score.masked_fill(~mask, -1e9), -1), center, side


def geometry(center, side, truth, span):
    lo1, hi1 = center - 0.5 * side, center + 0.5 * side
    lo2, hi2 = truth - 0.5 * span, truth + 0.5 * span
    inter = (torch.minimum(hi1, hi2) - torch.maximum(lo1, lo2)).clamp_min(0).prod(2)
    overlap = inter / (side.prod(2) + span.prod(2) - inter).clamp_min(1e-7)
    extent = torch.maximum(hi1, hi2) - torch.minimum(lo1, lo2)
    dist = (center - truth).square().sum(-1) / extent.square().sum(-1).clamp_min(1e-7)
    scale = (side.log() - span.log()).abs().sum(-1)
    return 1.0 - overlap + dist + 0.25 * scale, overlap


def valid_mean(values, present):
    return (values * present.float()).sum() / present.float().sum().clamp_min(1.0)


def cross(score, valid, t, seen):
    logp = F.log_softmax(score.masked_fill(~valid, -1e9), -1)
    return valid_mean(-(t * logp).sum(-1), seen)


def pair(observation, keys, t, groups, gain):
    valid = observation.present
    y = m.norm(torch.bmm(t[:, None, :], keys).squeeze(1))
    z = gain * (y @ observation.direction.T)
    logp = F.log_softmax(z.masked_fill(~valid[None], -1e9), -1)
    equal = (groups[:, None] == groups[None, :]) & valid[None, :]
    average = (logp * equal.float()).sum(1) / equal.sum(1).clamp_min(1)
    return valid_mean(-average, valid)


def evaluate(page, q, y, t, center, span, groups):
    u = page.blank
    base = cross(u, page.valid, t, q.present)
    ask = cross(u + q.delta, page.valid, t, q.present)
    answer = cross(u + y.delta, page.valid, t, y.present)
    locus, iou = geometry(page.center, page.span, center, span)
    area = (t * locus).sum(1).mean()
    seen = pair(q, page.key, t, groups[:, 0], m.QGAIN)
    visible = pair(y, page.mark, t, groups[:, 1], m.AGAIN)
    objective = 0.4 * base + ask + answer + 4.0 * area + 0.12 * seen + 0.25 * visible
    with torch.no_grad():
        order = torch.stack((u, u + q.delta, u + y.delta, u + q.delta + y.delta), 1)
        winners = order.masked_fill(~page.valid[:, None, :], -1e9).argmax(-1)
        hit = (iou.gather(1, winners) >= 0.5).float().mean(0)
    return objective, torch.cat(
        (torch.stack((base, ask, answer, area, seen, visible)).detach(), hit)
    )


def loss(model, data, ids):
    with torch.autocast(device_type=ids.device.type, enabled=False):
        grey, colour, paper = perturb(
            data["grey"][ids], data["colour"][ids], data["paper"][ids]
        )
    page, q, y = model(grey, colour, paper, data["strips"][ids])
    with torch.autocast(device_type=ids.device.type, enabled=False):
        law, center, span = target(model.sites, paper, data["label"][ids], page.valid)
        return evaluate(page, q, y, law, center, span, data["groups"][ids])
