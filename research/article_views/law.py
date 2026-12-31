"""An answer in a known view, with or without the likelihood of its owner."""

import torch
import torch.nn.functional as F


def losses(r, log_prior, members, target, lang):
    """For each record, one valid target and its unique owner.

    The data loader checks uniqueness before materializing a GPU batch.
    Padded memberships must contribute neither value nor gradient. A decrease
    of the returned support loss need not improve the winning interval.
    """
    if (
        target.shape != (r.logits.size(0), 1)
        or members.ndim != 2
        or log_prior.shape != r.strength.shape
    ):
        raise ValueError(
            "Expected one label slot per view and one membership row per question"
        )
    valid = members >= 0
    ix = members.clamp_min(0)
    support = (r.strength + log_prior)[ix].masked_fill(~valid, -torch.inf)
    correct = (target[:, 0] >= 0)[ix] & valid
    label = correct.to(torch.int64).argmax(dim=1)
    rows = ix.gather(1, label[:, None]).flatten()
    local = F.cross_entropy(r.logits[rows], target[rows, 0], reduction="none")
    owner = F.cross_entropy(support, label, reduction="none")
    language = F.cross_entropy(r.language[ix[:, 0]], lang, reduction="none")
    return local, owner, language
