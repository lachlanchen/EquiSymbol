"""A positive report without a localizable short quotation is still positive."""

import torch

from .window_reader import objective


def marginal(reading, prior, members, sites, language, answerable):
    """NLL with labels for the coarse answer action or for exact intervals.

    For an unlocated positive, conditioning on the event that a quotation
    exists leaves the relative posterior on locations unobserved. Compute
    the complementary logit via softplus to preserve very small gradients.
    """
    exact, lang = objective(reading, prior, members, sites, language, joint=True)
    valid = members >= 0
    which = members.clamp_min(0)
    located = (sites.ge(0).any(1)[which] & valid).any(1)
    totals = (reading.strength + prior)[which].masked_fill(~valid, -torch.inf)
    any_mark = torch.nn.functional.softplus(-torch.logsumexp(totals, dim=1))
    return torch.where(answerable & ~located, any_mark, exact), lang
