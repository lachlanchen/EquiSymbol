"""Learn question specificity over all addresses of acceptable answers."""

import torch
from torch.nn import functional as F

from radial.stream_selection_input import INTERVAL


def address_mass(scores, addresses):
    """Unnormalised log mass; -1 denotes padding, repeated answers have distinct addresses."""
    live = addresses >= 0
    torch._assert_async(live.any(1).all(), "Every answer set must be nonempty")
    values = scores.flatten(1).gather(1, addresses.long().clamp_min(0))
    return torch.logsumexp(values.masked_fill(~live, -torch.inf), 1)


def losses(scores, sizes, answers, pair_count):
    """Use consecutive pairs at the beginning of a batch. Remaining rows still train ordinary QA.

    answers are passage-relative codes. The two questions may occupy different widths.
    """
    if answers.ndim != 2 or sizes.shape != (len(answers), 2) or scores.size(0) != len(answers):
        raise ValueError("Inconsistent question roster")
    n = 2 * pair_count
    if not 0 <= n <= len(answers):
        raise ValueError("Bad number of paired examples")
    offset = sizes[:, :1].long() * INTERVAL

    def place(local, shift):
        return torch.where(local >= 0, local.long() + shift, -1)

    expected = place(answers, offset)
    own = address_mass(scores, expected)
    nll = torch.logsumexp(scores.flatten(1), 1) - own
    if n == 0:
        return nll, nll[:0], nll[:0]
    torch._assert_async((sizes[:n:2, 1] == sizes[1:n:2, 1]).all(), "Unequal page sizes")
    swapped = answers[:n].reshape(pair_count, 2, -1).flip(1).flatten(0, 1)
    other = address_mass(scores[:n], place(swapped, offset[:n]))
    difference = (own[:n] - other).reshape(pair_count, 2).sum(1)
    return nll, F.softplus(-difference), difference
