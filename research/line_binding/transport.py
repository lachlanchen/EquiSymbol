"""Transport a distribution over inclusive endpoints along an order-preserving injection."""

from dataclasses import dataclass

import torch
from torch import Tensor

TEMPERATURE = 2.0


@dataclass(frozen=True)
class Tape:
    ids: Tensor
    q: Tensor
    lengths: Tensor
    address: Tensor

    def lift(self, spans):
        """Translate each valid inclusive endpoint. Preserve padded pairs of -1."""
        if spans is None:
            return None
        flat = spans.reshape(spans.shape[0], -1)
        return self.address.gather(1, flat.clamp_min(0)).reshape_as(spans).masked_fill(spans < 0, -1)


def insert(ids: Tensor, q: Tensor, lengths: Tensor, adding: Tensor, values: Tensor):
    """Insert one new mark immediately before each chosen site, in its field.

    The mask is last constrained here so an arbitrary input mask cannot lift a
    legal interval beyond the native limit of 96 or put marks in the padding.
    """
    b, n = ids.shape
    a = torch.arange(n, device=ids.device).expand(b, -1)
    if n > 80:
        return Tape(ids, q, lengths, a)
    offered = adding & (a < lengths[:, None])
    count = offered.long().cumsum(-1)
    keep = offered & (count <= 8)
    target = a + count.clamp_max(8)
    # The extra sink is never part of a model input. There is no collision
    # outside this discarded coordinate, even at adjacent insertions.
    wide = ids.new_zeros((b, n + 9))
    wide.scatter_(1, target, ids)
    wide.scatter_(1, torch.where(keep, target - 1, n + 8), torch.where(keep, values, 0))
    return Tape(wide[:, :-1], q + (keep & (a < q[:, None])).sum(-1), lengths + keep.sum(-1), target)


def observation(ids, q, lengths, space, vocab, generator, damaged):
    """Generate the same stochastic schedule even for the undamaged comparisons."""
    b, n = ids.shape
    draw = torch.rand((9, b, n), device=ids.device, generator=generator)
    selected = draw[0, :, 0, None] < 0.5
    valid = torch.arange(n, device=ids.device)[None, :] < lengths[:, None]
    chosen = selected & valid
    change = chosen & (draw[1] < 0.09)
    extra = chosen & (draw[2] < 0.055)

    def noise(mix, place, global_):
        source = ids.gather(1, (place * lengths[:, None]).long().minimum(lengths[:, None] - 1))
        all_ids = (global_ * vocab).long().clamp_max(vocab - 1)
        return torch.where(mix < 0.5, space, torch.where(mix < 0.75, source, all_ids))

    replaced = torch.where(change, noise(*draw[3:6]), ids)
    view = insert(replaced, q, lengths, extra, noise(*draw[6:9]))
    tally = torch.stack(
        [
            lengths.sum(),
            selected.sum(),
            change.sum(),
            (replaced != ids).sum(),
            (view.lengths - lengths).sum(),
            (view.q - q).sum(),
        ]
    )
    if not damaged:
        view = Tape(ids, q, lengths, torch.arange(n, device=ids.device).expand(b, -1))
    return view, tally


def target_loss(scores, clean, address, temperature=TEMPERATURE):
    """KL of the *pushed-forward* teacher against the entire student law.

    Return the additional probability on intervals whose endpoints were not
    both original cells. Avoid building another dense batch of teacher targets.
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    k = scores.shape[-1]
    t = (clean.detach().flatten(1) / temperature).log_softmax(-1)
    z = (scores.flatten(1) / temperature).log_softmax(-1)
    lookup = (address[:, :, None] * k + address[:, None, :]).flatten(1)
    old = z.gather(1, lookup)
    gap = (t - old).masked_fill(t.isneginf(), 0.0)
    divergence = temperature**2 * (t.exp() * gap).sum(1)
    outside = 1 - old.detach().masked_fill(t.isneginf(), -torch.inf).exp().sum(1)
    return divergence, outside
