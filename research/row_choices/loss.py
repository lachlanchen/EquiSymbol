"""Training of two separate choices over shared candidate locations."""

import torch
from torch.nn import functional as F
from research.reading_transfer.interaction import INTERVAL, address_mass
from research.visual_phrases.learning import PAIR, rate


def competition(margins):
    """Penalise both possible reuses as well as the reversed assignment."""
    return F.softplus(-margins).sum(1)


def losses(scores, sizes, answers, pair_count):
    """Use consecutive pairs at the beginning of a batch. Remaining rows still train ordinary QA.

    answers are passage-relative codes. The two questions may occupy different widths.
    """
    if (
        answers.ndim != 2
        or sizes.shape != (len(answers), 2)
        or scores.size(0) != len(answers)
    ):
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
    margins = (own[:n] - other).reshape(pair_count, 2)
    return nll, competition(margins), margins.sum(1)


# Keep the diagnostic column for the original two-way ordering.
def train(net, opt, batch, step, total, alpha):
    f, gold, n = batch
    scale = rate(step, total)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * scale
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=gold.is_cuda):
        logits = net(f, alpha)
    nll, binding, delta = losses(logits, f.sizes, gold, n)
    loss = nll.mean() + PAIR * binding.sum() / max(1, n)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    torch._assert_async(
        torch.isfinite(loss) & torch.isfinite(norm),
        "Nonfinite gradient in visual reader",
    )
    opt.step()
    with torch.no_grad():
        local = logits.argmax(-1) - 96 * f.sizes[:, 0]
        hits = ((gold == local[:, None]) & (gold >= 0)).any(-1)
        both = hits[: 2 * n].reshape(n, 2).all(1).sum()
        constant = loss.new_tensor([len(hits), n, alpha])
        return (
            torch.stack(
                (
                    constant[0],
                    constant[1],
                    hits.sum(),
                    both,
                    (delta > 0).sum(),
                    nll.sum(),
                    binding.sum(),
                    norm,
                    constant[2],
                    loss,
                    ((f.words != 1).sum(-1) > 512).sum(),
                    (f.words != 1).sum(),
                )
            )
            .double()
            .detach()
        )
