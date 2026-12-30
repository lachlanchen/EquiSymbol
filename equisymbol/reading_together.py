"""Train a shared camera reader from two fixed laws on physical answers.

The teachers have incompatible hidden routes. They agree on the sample
space once a quotation is identified by its two page addresses, bank
replies have been pooled, and the two ways to decline have been merged.
There is no teacher or collection argument in the deployed forward pass.
"""

from typing import NamedTuple
import torch
from equisymbol.shared_turns import UNKNOWN
from equisymbol.turn_attention import WORDS


class Law(NamedTuple):
    # log P(quote), log P(reply 0), ..., log P(decline), ...
    branches: torch.Tensor
    # unnormalized within-passage log weight of choosing a particular view
    weights: torch.Tensor
    # window x span logits with no extra padding for the number of windows
    logits: torch.Tensor


def distribution(observed, prior, members, kind):
    """Return one row per request. Empty member slots have zero weight."""
    if kind == "joint":
        strength = observed.strength
        local = observed.logits
    elif kind in ("student", "words"):
        strength = observed.first
        local = observed.span.flatten(1)
    else:
        raise ValueError("Unknown reader")
    if (
        len(prior) != len(local)
        or local.ndim != 2
        or strength.shape != prior.shape
        or members.ndim != 2
    ):
        raise ValueError("Misaligned view weights or logits")
    live = members >= 0
    index = members.clamp_min(0)
    parts = (strength + prior)[index].masked_fill(~live, -torch.inf)
    quoted = parts.logsumexp(1, keepdim=True)
    if kind == "joint":
        # Joint can decline but has no other short answers.
        words = quoted.new_full((len(quoted), WORDS), -torch.inf)
        words[:, UNKNOWN] = 0
    else:
        log_weights = (prior[:, None] + observed.word)[index]
        words = log_weights.masked_fill(~live[:, :, None], -torch.inf).logsumexp(1)
        if kind == "student":
            # Never apply a second prior to the constant null route.
            v = words[:, UNKNOWN : UNKNOWN + 1]
            words = torch.cat(
                [
                    words[:, :UNKNOWN],
                    torch.logaddexp(v, torch.zeros_like(v)),
                    words[:, UNKNOWN + 1 :],
                ],
                dim=1,
            )
    return Law(torch.cat((quoted, words), 1).log_softmax(1), parts, local)


def information(student, target, members, *, locations):
    """Exact response cross entropy via the chain rule.

    H(Q,P) = H(branch Q, branch P) + Q(quote) H(address Q, address P).
    A quote address has a unique owning view. Pool equal bank replies
    before taking logs. Never assign an address to an unanswered request.
    """
    q = target.branches.detach().exp()
    branch = -(q * student.branches).sum(1)
    if not locations:
        return branch, torch.zeros_like(branch)
    # One conditional endpoint law per real view. Targets can contain
    # true -inf. Do not multiply a padded student's -inf by zero.
    authority = target.logits.detach().softmax(1)
    own = student.logits.log_softmax(1)
    local = -(authority * own.masked_fill(authority == 0, 0)).sum(1)
    conditional = student.weights.log_softmax(1)
    log_view = conditional.masked_fill(members < 0, 0)
    w = target.weights.detach().softmax(1)
    inner = (w * (local[members.clamp_min(0)] - log_view)).sum(1)
    return branch, q[:, 0] * inner


def teaching(student, teacher, y, labels, *, article, locations):
    prior, members, _, _ = y
    learner = distribution(student, prior, members, "student")
    fixed = distribution(teacher, prior, members, "joint" if article else "words")
    coarse, details = information(learner, fixed, members, locations=locations)
    return torch.stack((coarse, details), 1) * (labels[:, 3:4].to(coarse.dtype) * 0.5)
