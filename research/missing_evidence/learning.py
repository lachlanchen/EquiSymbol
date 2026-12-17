"""Training-only predictor. Every shipped tensor keeps its inherited shape."""

from hashlib import sha256

import torch
from torch import nn
from research.reading_transfer import interaction, batches, learning
from . import mask

ARMS = ("early", "missing")
FIELDS = (*learning.FIELDS, "direction", "right_half", "direction_norm")


def adjustable(key):
    return learning.adaptable(key) or key.startswith("early.")


def stationary(net):
    digest = sha256()
    for k, v in sorted(net.state_dict().items()):
        if adjustable(k):
            continue
        digest.update(k.encode())
        digest.update(str(tuple(v.shape)).encode())
        digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class CourseModel(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.predictor = nn.Parameter(torch.eye(256, device=next(net.parameters()).device))

    def optimizer(self):
        self.net.eval().requires_grad_(False)
        for block in (self.net.early, self.net.late, self.net.blocks, self.net.ends):
            block.train().requires_grad_(True)
        self.net.length.requires_grad_(True)
        assert all(adjustable(k) == p.requires_grad for k, p in self.net.named_parameters())
        ps = [p for p in self.parameters() if p.requires_grad]
        assert not self.net.encoder.training
        assert self.predictor.numel() == 65536
        if sum(p.numel() for p in ps) != 1598434 + 65536:
            raise ArithmeticError("Parameter roster changed")
        torch.manual_seed(batches.SEED)
        return torch.optim.AdamW(ps, lr=1e-4, weight_decay=0.01, betas=(0.9, 0.95), fused=ps[0].is_cuda)


def update(run, optimizer, bank, batch, marks, step, total, arm):
    if arm not in ARMS:
        raise ValueError("Choose early or missing")
    net = run.net
    page, gold, k = batch
    n = len(gold)
    for group in optimizer.param_groups:
        group["lr"] = batches.rate(step, total)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(bank.device.type, dtype=torch.bfloat16, enabled=bank.is_cuda):
        scores = net(page, bank)
    nll, assignment, margin = interaction.losses(scores.float(), page.sizes, gold, k)
    base = (nll.sum() + assignment.sum()) / n
    base.backward()
    if k:
        if marks is None or len(marks) != k:
            raise ValueError("Mismatch in paired rows")
        with torch.autocast(bank.device.type, dtype=torch.bfloat16, enabled=bank.is_cuda):
            align = mask.predict(net, run.predictor, bank, page, marks)
        penalty = (1 - align).sum() * (float(arm == "missing") / n)
        penalty.backward()
        slope = run.predictor.grad.norm()
    else:
        if marks is not None:
            raise ValueError("Unexpected masks")
        align = base.new_empty(0)
        slope = penalty = base.new_zeros(())
    grads = torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0, foreach=True)
    with torch.no_grad():
        choices = scores.argmax(1) - page.sizes[:, 0] * interaction.INTERVAL
        correct = (choices[:, None] == gold).any(1)
        both = correct[: 2 * k].view(k, 2).all(1)
        values = torch.stack(
            [
                base.new_tensor(n),
                base.new_tensor(k),
                nll.sum(),
                assignment.sum(),
                correct.sum(),
                both.sum(),
                (margin > 0).sum(),
                base + penalty,
                grads,
                align.sum(),
                (align > 0).sum(),
                slope,
            ]
        ).double()
        torch._assert_async(torch.isfinite(values).all(), "Non-finite loss or derivative")
    optimizer.step()
    return values


def report(total, n):
    x = learning.report(total[: len(learning.FIELDS)], n)
    d, positive, norm = total[-3:].tolist()
    x.update(
        mean_alignment=d / max(1, x["pairs"]),
        positive_alignment=int(positive),
        mean_predictor_gradient=norm / n,
    )
    return x
