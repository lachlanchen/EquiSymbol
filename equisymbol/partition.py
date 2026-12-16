"""Transfer a teacher's entire visual alphabet with at most two conditional rows.

Heads share a partition: singletons, then contiguous groups with a possibly
short final row. Only the teacher chooses the residual group. Sample at
training time, discard this object at inference.
"""

from __future__ import annotations
from typing import NamedTuple
import torch
import torch.nn.functional as F


class Terms(NamedTuple):
    """Per-decision losses in nats, with no mixing or length weighting."""

    supervised: torch.Tensor
    transferred: torch.Tensor


class _Plan(NamedTuple):
    root: torch.Tensor
    truth: torch.Tensor
    slot: torch.Tensor
    anchor: torch.Tensor
    mass: torch.Tensor
    remainder: torch.Tensor
    others: torch.Tensor


@torch.no_grad()
def _plan(logits, target, singles, fan):
    # Direct labels still get a useful conditional row from the most
    # probable group. An earlier group wins a tie.
    group_logits = logits[:, singles:]
    groups = group_logits.size(1)
    location = (target - singles).clamp_min(0)
    tail = target >= singles
    anchor = torch.where(tail, location // fan, group_logits.argmax(-1))
    truth = torch.where(tail, singles + anchor, target)
    slot = (location % fan).masked_fill(~tail, -100)
    probability = logits.softmax(-1)
    grouped = probability[:, singles:]
    chosen = grouped.gather(1, anchor[:, None]).squeeze(1)
    mask = torch.arange(groups, device=anchor.device)[None, :] == anchor[:, None]
    # Sum positive contributions. Subtraction from one includes singletons
    # and can erase a small but nonzero residual.
    remainder = grouped.masked_fill(mask, 0).sum(-1)
    others = group_logits.masked_fill(mask, -torch.inf)
    return _Plan(probability, truth, slot, anchor, chosen, remainder, others)


@torch.no_grad()
def _sample(others, generator):
    # Exponential race in log space, without a device-to-host read.
    if others.shape[-1] == 1:
        return torch.zeros(len(others), dtype=torch.long, device=others.device)
    noise = torch.empty_like(others).exponential_(generator=generator)
    return (others - noise.clamp_min_(torch.finfo(noise.dtype).tiny).log_()).argmax(-1)


class PartitionTutor:
    """An exact root and anchor plus one unbiased residual contribution.

    Each head implements root(h), project(h), inside(projected, groups),
    and the buffers bias, valid and bank. The inside method accepts an
    N by 1 by D projection and N by 2 group indices. During backprop only
    the student receives gradients. Construct once after device placement.
    """

    def __init__(self, student, teacher):
        if student is teacher or student.valid.ndim != 2:
            raise ValueError("Use two independent heads with a rectangular partition")
        groups, fan = student.valid.shape
        singles = student.bias.numel() - groups
        if min(groups, fan) < 1 or singles < 0 or len(student.bank) <= singles:
            raise ValueError("Empty or incomplete partition")
        if (
            student.bank.device != teacher.bank.device
            or student.bank.dtype != teacher.bank.dtype
            or student.valid.dtype != torch.bool
            or teacher.valid.dtype != torch.bool
            or student.bias.shape != (singles + groups,)
            or teacher.bias.shape != student.bias.shape
            or not torch.equal(student.valid, teacher.valid)
            or not torch.equal(student.bank, teacher.bank)
        ):
            raise ValueError("The student and teacher must address the same pictures")
        expected = singles + torch.arange(groups * fan, device=student.valid.device) < len(student.bank)
        if (
            not torch.equal(expected.reshape(groups, fan), student.valid)
            or not bool(student.valid[:, -fan].all())
            or len(student.bank) > singles + groups * fan
        ):
            raise ValueError("Only the last group may be short")
        self.student, self.teacher = student, teacher
        self.singles, self.fan = singles, fan

    def __call__(self, student_state, teacher_state, target, *, generator):
        if (
            target.ndim != 1
            or target.dtype != torch.long
            or target.device != self.student.bank.device
            or any(
                h.ndim != 2 or len(h) != len(target) or h.device != target.device
                for h in (student_state, teacher_state)
            )
            or not isinstance(generator, torch.Generator)
        ):
            raise ValueError(
                "Supply aligned states, one local integer target per drawing and an independent generator"
            )
        torch._assert_async(
            ((target >= 0) & (target < len(self.student.bank))).all(), "Invalid drawing target"
        )
        with torch.no_grad():
            root = self.teacher.root(teacher_state).float() + self.teacher.bias
            plan = _plan(root, target, self.singles, self.fan)
            other = _sample(plan.others, generator)
        return self._score(student_state, teacher_state, plan, other)

    def _score(self, online, frozen, plan, other):
        groups = torch.stack((plan.anchor, other), dim=-1)
        valid = self.student.valid[groups]
        with torch.no_grad():
            teacher = self.teacher.inside(self.teacher.project(frozen)[:, None, :], groups)
            local = teacher.float().masked_fill(~valid, -torch.inf).softmax(-1)
        root = (self.student.root(online).float() + self.student.bias).log_softmax(-1)
        raw = self.student.inside(self.student.project(online)[:, None, :], groups)
        member = raw.float().masked_fill(~valid, -torch.inf).log_softmax(-1)
        hard = F.nll_loss(root, plan.truth, reduction="none") + F.nll_loss(
            member[:, 0], plan.slot, reduction="none"
        )
        # Mask after log normalization too. Multiplying zero by -inf
        # otherwise gives NaN for short groups.
        sub = -(local * member.masked_fill(~valid, 0)).sum(-1)
        soft = -(plan.root * root).sum(-1) + plan.mass * sub[:, 0] + plan.remainder * sub[:, 1]
        return Terms(hard, soft)
