"""Exact filtering of a hidden copy position, conditioned on visible responses.

A zero in the source stream is a field separator, including at each end.
In the answer stream zero denotes EOS. Matched copies remain separate until
after the emitted mark has been chosen. A generation resets the address.
"""

import torch

SMOOTH = 2.0**-16
RETURN = 2.0**-12


def move(previous, x):
    """Probability of arrival if the reader always followed a legal predecessor."""
    return torch.nn.functional.pad(previous[..., :-1], (1, 0)) * (x > 0)


def observed(x, y, jump, drawn, gate):
    """Reference law. Inputs are fresh jump masses and the observed drawing mass.

    x is B by P, y is B by T, jump is B by T by P. drawn and gate are B by T.
    Returns natural log scores for the T observed marks. No latent path is fixed.
    """
    prev = torch.zeros_like(jump[:, 0])
    result = []
    for j in range(y.shape[1]):
        u = move(prev, x)
        g = gate[:, j]
        reset = 1 - g * u.sum(-1)
        mass = (g[:, None] * u + reset[:, None] * jump[:, j]) * (
            (x == y[:, j, None]) & (x > 0)
        )
        total = reset * drawn[:, j] + mass.sum(-1)
        prev = mass / total[:, None]
        result.append(total.log())
    return torch.stack(result, dim=-1)


def likelihood(x, y, jump, drawn, gate, accelerated=True):
    assert x.ndim == y.ndim == 2 and x.shape[0] == y.shape[0] and y.size(1) > 0
    assert jump.shape == (*y.shape, x.size(1)) and gate.shape == drawn.shape == y.shape
    if accelerated and x.is_cuda:
        from .lanes import parallel

        return parallel(x, y, jump, drawn, gate)
    return observed(x, y, jump, drawn, gate)


def proposal(logits, slot, gate, enabled):
    """Unconditional fresh masses. Reserve positive probability at every bank image."""
    flag = gate[..., 0].float()
    p = logits.float().softmax(-1)
    g = (1 - SMOOTH) * torch.sigmoid(-flag[..., None]) * p + SMOOTH / p.shape[-1]
    j = (1 - SMOOTH) * torch.sigmoid(flag[..., None]) * slot.float().softmax(-1)
    a = (
        (1 - RETURN) * gate[..., 1].float().sigmoid()
        if enabled
        else torch.zeros_like(flag)
    )
    return g, j, a


def write(prev, x, g, j, a, capacity):
    """Choose a visible mode before committing to any particular provenance.

    Input-only shapes follow all drawing addresses, in first appearance order.
    A selected picture's reported source is the largest single origin. The state
    for the next update uses the whole posterior, independent of this witness.
    """
    shifted = move(prev, x)
    reset = 1 - a * shifted.sum(-1)
    fresh = reset[:, None] * g
    jumps = reset[:, None] * j
    carried = a[:, None] * shifted
    points = jumps + carried
    law = torch.nn.functional.pad(fresh, (0, capacity - fresh.size(1)))
    law = law.scatter_add(-1, x, points)
    total, winner = law.max(-1)
    if capacity > g.size(1):
        # A neighbour in a batch may have introduced this novel picture first.
        # Resolve ties in the current Q, gap, P order, independent of the batch.
        tied = (law.gather(1, x) == total[:, None]) & (x > 0)
        first = tied.to(torch.int32).argmax(-1, keepdim=True)
        winner = torch.where(winner < g.size(1), winner, x.gather(1, first)[:, 0])
    mask = (x == winner[:, None]) & (x > 0)
    updated = points * mask / total[:, None]
    top_j, source_j = (jumps * mask).max(-1)
    top_c, source_c = (carried * mask).max(-1)
    ink_id = winner.clamp_max(g.size(-1) - 1)
    top_draw = fresh.gather(1, ink_id[:, None]).squeeze(1) * (winner < g.size(-1))
    part, route = torch.stack([top_draw, top_j, top_c], -1).max(-1)
    source = torch.where(route == 0, -1, torch.where(route == 1, source_j, source_c))
    return winner, updated, route, source, total, part, top_draw, law
