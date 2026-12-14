"""Train the unchanged interval reader on two questions and two assignments."""

import math
import torch
from torch.nn import functional as F

ARMS = ("repeat", "mean", "worst")


def risk(scores, targets, arm):
    """Rows per packet: question 0, 1 on AB and again 0, 1 on BA.

    Adjacent clean / intervention packets alternate in each language. In the
    repeat arm the two packets are both clean. The intervention flag, target
    and packet boundaries never enter the reader. amax shares gradient at ties.
    """
    if (
        arm not in ARMS
        or scores.ndim != 2
        or not len(scores)
        or len(scores) % 8
        or targets.shape != (len(scores),)
        or targets.dtype != torch.long
    ):
        raise ValueError("Need paired packets and singleton target indices")
    ids = targets.view(-1, 4)
    torch._assert_async((ids[:, :2] == ids[:, 2:]).all(), "Labels moved with appearance")
    losses = F.cross_entropy(scores.float(), targets, reduction="none").reshape(-1, 4)
    worst = losses.amax(dim=1)
    average = losses.mean(dim=1)
    odd = worst[1::2] if arm == "worst" else average[1::2]
    loss = (average[::2].mean() + odd.mean()) * 0.5
    with torch.no_grad():
        hits = (scores.argmax(-1) == targets).view(-1, 4)
        joint = hits.all(-1)
        # Strict majority of each enrolled target implies joint greedy success.
        certified = worst < math.log(2) - 1.0e-5
        torch._assert_async((~certified | joint).all(), "Unreliable singleton majority")
        counts = [
            loss,
            losses.sum(),
            hits.sum(),
            joint[::2].sum(),
            joint[1::2].sum(),
            certified[::2].sum(),
            certified[1::2].sum(),
            (-worst).exp().sum(),
        ]
        return loss, torch.stack(counts).double()
