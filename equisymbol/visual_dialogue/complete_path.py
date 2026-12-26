"""One risk per question, including every word and the closing action in both prints.

The log of the mean inverse probability is tilted empirical risk at unit tilt
(Li et al., 2021). Normalizing inside each two-print path leaves a unit of
gradient weight for that question, concentrated at its most doubtful actions.
"""

import math
import torch
from torch.nn import functional as F
from . import surface


def aggregate(losses, rule):
    """Average NLL or log arithmetic mean of inverse target probabilities."""
    if losses.ndim != 1 or not len(losses) or not losses.is_floating_point():
        raise ValueError("Use a vector of action losses")
    if rule == "mean":
        return losses.mean()
    if rule == "tilt":
        return torch.logsumexp(losses, 0) - math.log(len(losses))
    raise ValueError("Unknown training rule")


def positions(logits, replies):
    """Use the same legal addresses and the same order as the visual writer."""
    if len(replies) != 2 or not replies[0] or tuple(replies[0]) != tuple(replies[1]):
        raise ValueError("Supply the same teaching path in two prints")
    actions = tuple(replies[0])
    if actions[-1] not in surface.STOPS or not all(
        isinstance(k, int) and not isinstance(k, bool) and 0 <= k < surface.CONTENT
        for k in actions[:-1]
    ):
        raise ValueError("Every word must precede a single final stop")
    if (
        logits.ndim != 2
        or logits.shape[0] != 2 * len(actions)
        or logits.shape[1] <= max(surface.STOPS)
    ):
        raise ValueError("One full score vector per action")
    good = torch.cat(
        [logits[:, : surface.CONTENT], logits[:, list(surface.STOPS)]], dim=1
    )
    if good.dtype in (torch.bfloat16, torch.float16):
        good = good.float()
    end = surface.CONTENT + surface.STOPS.index(actions[-1])
    index = torch.tensor(
        (actions[:-1] + (end,)) * 2, device=good.device, dtype=torch.long
    )
    return F.cross_entropy(good, index, reduction="none")


def loss(logits, replies, rule):
    f = positions(logits, replies)
    risk = aggregate(f, rule)
    with torch.no_grad():
        aux = torch.stack(
            (
                f.mean(),
                aggregate(f, "tilt"),
                f.max(),
                torch.softmax(f, 0).max(),
                (f.max() < math.log(2)).float(),
            )
        )
    return risk, aux
