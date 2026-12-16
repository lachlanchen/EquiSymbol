"""Fine-tune the question path without modifying the context used by the writer."""

from __future__ import annotations
from hashlib import sha256

import torch
import numpy as np

from . import batches, interaction, geometry

ARMS = ("ordinary", "interaction")
OPEN = ("late.", "blocks.", "ends.")
FIELDS = ("queries", "pairs", "nll", "assignment", "exact", "both", "positive", "objective", "gradient")


def adaptable(k):
    return k == "length" or k.startswith(OPEN)


def backbone(net):
    h = sha256()
    for name, v in sorted(net.state_dict().items()):
        if adaptable(name):
            continue
        h.update(name.encode())
        h.update(str(tuple(v.size())).encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def configure(net):
    net.requires_grad_(False).eval()
    trainable = []
    for k, p in net.named_parameters():
        if adaptable(k):
            p.requires_grad_(True)
            trainable.append(p)
    for module in (net.late, net.blocks, net.ends):
        module.train()
    assert all(not m.training for m in (net.encoder, net.canvas, net.names, net.early))
    assert trainable and sum(p.numel() for p in trainable) == net.inventory()["selection"] - sum(
        p.numel() for p in net.early.parameters()
    )
    torch.manual_seed(batches.SEED)
    return torch.optim.AdamW(
        trainable,
        lr=0.0001,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        fused=trainable[0].device.type == "cuda",
    )


def update(net, optimizer, bank, batch, step, total, arm):
    if arm not in ARMS:
        raise ValueError("Unknown question loss")
    page, gold, k = batch
    n = len(gold)
    use_cuda = bank.is_cuda
    for group in optimizer.param_groups:
        group["lr"] = batches.rate(step, total)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(bank.device.type, dtype=torch.bfloat16, enabled=use_cuda):
        logits = net(page, bank)
    nll, extra, margin = interaction.losses(logits.float(), page.sizes, gold, k)
    cost = (nll.sum() + float(arm == "interaction") * extra.sum()) / n
    cost.backward()
    grads = torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0, foreach=True)
    with torch.no_grad():
        locations = logits.argmax(1) - page.sizes[:, 0] * interaction.INTERVAL
        correct = (locations[:, None] == gold).any(1)
        both = correct[: 2 * k].view(k, 2).all(1)
        record = torch.stack(
            [
                cost.new_tensor(n),
                cost.new_tensor(k),
                nll.sum(),
                extra.sum(),
                correct.sum(),
                both.sum(),
                (margin > 0).sum(),
                cost,
                grads,
            ]
        ).double()
        torch._assert_async(torch.isfinite(record).all(), "Non-finite learning objective")
    optimizer.step()
    return record


def report(total, m):
    x = dict(zip(FIELDS, total.tolist(), strict=True))
    for k in ("queries", "pairs", "exact", "both", "positive"):
        assert x[k] == int(x[k])
        x[k] = int(x[k])
    x["nll"] /= x["queries"]
    x["assignment"] /= max(1, x["pairs"])
    x["objective"] /= m
    x["gradient"] /= m
    return x


def prepare(plan, device):
    course = batches.Course(geometry.LAY, device)
    assert [batches.digest(r) for r in course.plans] == plan["schedules"] and course.length == plan[
        "updates"
    ]
    bank = torch.from_numpy(np.load(geometry.BANK, allow_pickle=False)).to(device)
    assert bank.shape == (plan["bindings"]["glyphs"] + 1, 384)
    return course, bank
