"""Answer by a latent field address and a separately learned relation to a value."""

from __future__ import annotations
import torch
from torch.nn import functional as F
from equisymbol import form_queries as q

BATCH = 4
STEPS = 4096
RATE = 0.001
SEED = 617343


def iou(a, b):
    x, y = a.chunk(2, -1)
    u, v = b.chunk(2, -1)
    common = (torch.minimum(y, v) - torch.maximum(x, u)).clamp_min(0).prod(-1)
    area = (y - x).prod(-1) + (v - u).prod(-1)
    return common / (area - common).clamp_min(1e-6)


def positives(overlap, valid):
    active = valid.unsqueeze(-1) & (overlap >= 0.3)
    mass = overlap.pow(3) * active
    return mass / mass.sum(-1, keepdim=True).clamp_min(1e-6)


def align(predicted, confidence, gold, roles, pairs):
    # The labels remain outside the forward pass. Nothing is injected at a
    # missing address to correct a camera miss.
    overlap = iou(gold.unsqueeze(2), predicted.unsqueeze(1))
    overlap = overlap.masked_fill((confidence <= -1e3).unsqueeze(1), 0)

    def column(part):
        index = pairs[..., part]
        obs = q.gather(overlap.transpose(1, 2), index.clamp_min(0))
        return positives(obs, index >= 0)

    labels = []
    for r in (q.KEY, q.VALUE):
        best = overlap.masked_fill((roles != r).unsqueeze(-1), 0.0).amax(1)
        labels.append((best >= 0.3).float())
    return column(0), column(1), torch.stack(labels, -1)


def cross(log, truth):
    numerator = (log * truth).sum()
    return -numerator / truth.sum().clamp_min(1.0)


def loss(first, pairs, marginal, key, value, label, reply, roles):
    keys = cross(first, key)
    # A key and a destination cannot be the same proposal. Normalize
    # the remaining links across all retained name-value pairs.
    links = key.transpose(1, 2) @ value
    diag = torch.eye(links.shape[-1], device=links.device, dtype=torch.bool).unsqueeze(0)
    direct = cross(pairs.masked_fill(diag, 0.0), links.masked_fill(diag, 0.0))
    summed = cross(marginal, value)
    predicted = torch.stack((label, reply), -1)
    role = F.binary_cross_entropy_with_logits(predicted, roles, weight=(1.0 + 4.0 * roles))
    return torch.stack([keys, direct, summed, role])


class Batches:
    def __init__(self, course, arrays):
        self.data = course
        self.page = arrays
        self.order = None
        self.n = len(arrays["pairs"])
        self.pos = 0

    def draw(self):
        if self.pos < BATCH:
            more = torch.randperm(self.n, device=self.data["score"].device)
            if self.pos:
                more = torch.cat((more, self.order[: self.pos]))
            self.order = more
            self.pos = len(more)
        self.pos -= BATCH
        return self.order[self.pos : self.pos + BATCH]

    def objective(self, net):
        ids = self.draw()

        def batch(k):
            return self.data[k].index_select(0, ids)

        def from_table(k):
            return self.page[k].index_select(0, ids)

        regions = q.Regions(batch("positions"), batch("score"), batch("roles"))
        visual = batch("visual")
        annotations = from_table("pairs").long()
        columns = annotations[..., 2].clamp_min(0)
        face = torch.randint(0, 2, columns.shape, device=ids.device)
        ask = self.data["encodings"][columns, face]
        similar = self.data["temperature"] * (ask @ visual.transpose(-1, -2))
        key, dest, labels = align(
            regions.boxes, regions.score, from_table("boxes"), from_table("roles"), annotations
        )
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda):
            k, links, names, answers = net(regions, visual)
        first, pairs, marginal = q.address(similar, k, links)
        v = loss(first, pairs, marginal, key, dest, names, answers, labels)
        return v[0] + v[1] + v[2] + 0.6 * v[3], v
