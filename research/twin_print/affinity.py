"""Overlap of the two pushforwards onto actual first glyphs and boundary events.

Reduce in the log domain. Distinct words starting with the same physical edge
must pool before comparing conditions. No visual second view exists at test.
"""

from itertools import groupby
import torch

from equisymbol.visual_dialogue import question_contrast as q, surface


class Partition:
    def __init__(self, keys, device):
        if not keys or min(keys) < 0 or any(len(k) < 2 for k in keys.values()):
            raise ValueError("Incomplete physical keys")
        order = sorted(keys, key=keys.get)
        sizes = [len(list(g)) for _, g in groupby(order, lambda j: keys[j][:2])]
        assert min(sizes) > 0 and sum(sizes) == len(keys)
        self.permutation = torch.tensor(order, device=device)
        self.sizes = torch.tensor(sizes, device=device)
        # Unique inverse into physically sorted legal actions. Out-of-alphabet
        # values (including internal controls) never participate in the law.
        self.inverse = {w: j for j, w in enumerate(order)}
        self.group = torch.repeat_interleave(
            torch.arange(len(sizes), device=device), self.sizes, output_size=len(order)
        )

    @classmethod
    def real(cls, device):
        paths = q.branches().by_id
        assert len(paths) == surface.CONTENT + len(surface.STOPS)
        index = surface.partner()
        labels = (*range(surface.CONTENT), *surface.STOPS)
        assert tuple(int.from_bytes(paths[j][:2], "big") for j in labels) == tuple(
            index.roots.tolist()
        )
        assert len({paths[j][:2] for j in surface.STOPS}) == 2
        return cls(paths, device)

    def push(self, ordered):
        lengths = self.sizes.expand(len(ordered), -1).contiguous()
        highest = torch.segment_reduce(
            ordered.detach(), "max", lengths=lengths, axis=1, unsafe=True
        )
        terms = (ordered - highest.index_select(1, self.group)).exp()
        return (
            highest
            + torch.segment_reduce(
                terms, "sum", lengths=lengths, axis=1, unsafe=True
            ).log()
        )

    def report(self, logits, labels):
        n = len(labels)
        if not n or logits.ndim != 2 or logits.shape[0] != 2 * n:
            raise ValueError("Two ordered copies of every target decision are required")
        try:
            y = [self.inverse[i] for i in labels]
        except KeyError as e:
            raise ValueError("Illegal action") from e
        a = logits.index_select(1, self.permutation)
        if a.dtype != torch.float64:
            a = a.float()
        y = torch.tensor(y * 2, device=logits.device).view(-1, 1)
        actual = a.gather(1, y).squeeze(1)
        scale = a.logsumexp(1)
        loss = (scale - actual).mean()
        x, z = (self.push(a) - scale[:, None]).chunk(2)
        distance = -torch.logsumexp((x + z) * 0.5, dim=1)
        return loss, distance.mean()

    def loss(self, logits, replies, arm):
        if (
            len(replies) != 2
            or replies[0] != replies[1]
            or arm not in ("mean", "affinity")
        ):
            raise ValueError("Expected a matched history")
        q.validate(replies)
        ce, h = self.report(logits, replies[0])
        return (ce + h if arm == "affinity" else ce), torch.stack(
            (ce.detach(), h.detach())
        ).double()
