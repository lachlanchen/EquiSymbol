"""Allocate one long layer's budget to all repeated visual transformations."""

import torch
from torch import nn
from torch.nn import functional as F

from equisymbol.grouped_reading import MODES as ARMS, Field, extra, kept, FREED, ADDED
from research.reading_transfer import interaction, batches
from research.missing_evidence import mask, learning as earlier

FIELDS = earlier.FIELDS
report = earlier.report


def stationary(net):
    return earlier.stationary(Immutable(net))


class Immutable:
    def __init__(self, net):
        self.net = net

    def state_dict(self):
        return kept(self.net.state_dict())


class CourseModel(nn.Module):
    def __init__(self, teacher, arm, latent):
        super().__init__()
        if arm not in ARMS or not isinstance(latent, bool):
            raise ValueError("Specify one signed training arm")
        with torch.random.fork_rng(devices=[]):
            self.net = Field(arm)
        self.latent = latent
        initial = {k: t for k, t in teacher.state_dict().items() if not k.startswith("blocks.1.")}
        miss = self.net.load_state_dict(initial, strict=False)
        assert not miss.unexpected_keys and set(miss.missing_keys) == {
            k for k in self.net.state_dict() if extra(k)
        }
        self.net.to(next(teacher.parameters()).device)
        if stationary(self.net) != earlier.stationary(teacher):
            raise ArithmeticError("Shared base changed")
        if latent:
            self.predictor = nn.Parameter(torch.eye(256, device=next(teacher.parameters()).device))
            # The target is exactly the shared encoder, even with trained factors.
            # Keep references to existing tensors only, without extra registered parameters.
            object.__setattr__(self, "target", self.net.plain().eval())
            assert set(map(id, self.target.parameters())) <= set(map(id, self.net.parameters()))
        else:
            self.predictor = None

    def optimizer(self):
        net = self.net.eval().requires_grad_(False)
        for block in (net.early, net.late, net.blocks, net.ends):
            block.train().requires_grad_(True)
        net.length.requires_grad_(True)
        for k, p in net.named_parameters():
            if extra(k):
                p.requires_grad_(True)
            assert p.requires_grad == (earlier.adjustable(k) or extra(k))
        ps = [p for p in self.parameters() if p.requires_grad]
        count = 1598434 - FREED + ADDED * (net.kind == "grouped") + 65536 * self.latent
        if sum(p.numel() for p in ps) != count:
            raise ArithmeticError("Parameter roster changed")
        torch.manual_seed(batches.SEED)
        return torch.optim.AdamW(ps, lr=1e-4, weight_decay=0.01, betas=(0.9, 0.95), fused=ps[0].is_cuda)

    def align(self, bank, page, marks):
        difference = mask.differences(self.target, bank, page, marks)
        damaged, query = mask.conceal(page, marks)
        hidden = self.net.states(damaged, bank)
        u = mask.collapse(hidden, query)
        return mask.alignment(F.linear(u[0::2] - u[1::2], self.predictor), difference)


def update(run, optimizer, bank, batch, marks, step, total, arm):
    if arm not in ARMS or arm != run.net.kind:
        raise ValueError("Choose grouping or layer deletion")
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
    if k and run.latent:
        if marks is None or len(marks) != k:
            raise ValueError("Mismatch in paired rows")
        with torch.autocast(bank.device.type, dtype=torch.bfloat16, enabled=bank.is_cuda):
            align = run.align(bank, page, marks)
        penalty = (1 - align).sum() * (1.0 / n)
        penalty.backward()
        slope = run.predictor.grad.norm()
    else:
        if run.latent and marks is not None:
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
