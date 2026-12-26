"""One normalized complete-answer loss per source. No address target at input."""

from types import SimpleNamespace
import math
import numpy as np
import torch
from equisymbol.visual_dialogue import page_alphabet as p, prompt, network as n
from research.inline_glyphs import learn
from research.visual_dialogue import blocks, learn as base

STEPS = 768


def fresh(net, mode):
    torch.manual_seed(learn.SEED)
    writer = p.Writer(net, mode).to(net.lm_head.weight.device)
    fast = [
        v for m in (writer.switch, writer.read, writer.send) for v in m.parameters()
    ]
    op = torch.optim.AdamW(
        [
            dict(params=writer.update.parameters(), lr=learn.rate(1, STEPS)),
            dict(params=fast, lr=learn.rate(1, STEPS) * 2),
        ],
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=True,
    )
    assert sum(v.numel() for v in writer.parameters()) == sum(
        v.numel() for g in op.param_groups for v in g["params"]
    )
    return writer, op


def row_ids(rows, width, device):
    sequence = torch.full((len(rows), width), prompt.PAD, dtype=torch.long)
    for i, r in enumerate(rows):
        a = r["ids"] + r["y"][:-1]
        if len(a) > width:
            raise ValueError("Mismatched input length")
        sequence[i, : len(a)] = torch.as_tensor(a)
    return sequence.to(device)


def frame(writer, rows, page):
    if writer.mode == "page":
        return page
    if writer.mode != "index":
        raise ValueError(writer.mode)
    z = np.zeros(tuple(page.shape), np.float32)
    for j, r in enumerate(rows):
        count = r["count"]
        z[j, :count] = writer.frame.bases[count]
    return torch.as_tensor(z, device=page.device)


def cached(fd, t, j, group, turns, device):
    rows = [turns[i] for i in group]
    starts = [len(r["ids"]) for r in rows]
    targets = [r["y"] for r in rows]

    def fetch(tag):
        return fd.get_tensor(blocks.key(t, j, tag))

    for key, value in blocks.describe(group, starts, targets).items():
        old = fetch(key)
        if value.dtype != old.dtype or not torch.equal(value, old):
            raise ValueError("Changed training row")
    x, pos, z = (fetch(k).to(device) for k in ("x", "pos", "teacher"))
    if (
        len(x) != len(rows)
        or x.dtype != torch.bfloat16
        or pos.shape != (4, *x.shape[:2])
        or z.shape != (len(x), 9, 4096)
        or z.dtype != torch.float32
    ):
        raise ValueError("Corrupt cached geometry")
    return x, pos, z, starts, rows


def forward(net, writer, batch):
    x, pos, page, starts, rows = batch
    codes = frame(writer, rows, page)
    sequence = row_ids(rows, x.shape[1], x.device)
    shown = p.enter(x, sequence, codes, writer.ids)
    hidden = n.complete(net.model, shown, pos)
    index = torch.tensor(
        [i for i, r in enumerate(rows) for _ in r["y"]], device=x.device
    )
    expected = codes.index_select(0, index)

    def score(head, h, count):
        return writer.readout(head, h, count, expected)

    view = SimpleNamespace(ids=writer.ids, readout=score)
    return learn.loss(net.lm_head, view, hidden, starts, rows)


def step(net, writer, op, stream, number):
    lr = learn.rate(number, STEPS)
    op.param_groups[0]["lr"] = lr
    op.param_groups[1]["lr"] = 2 * lr
    op.zero_grad(set_to_none=True)
    nrows = labels = 0
    sums = 0
    with writer.update.apply_to(net.model):
        for batch in stream:
            loss, stats = forward(net, writer, batch)
            (loss / learn.BATCH).backward()
            sums = sums + stats
            nrows += len(batch[4])
            labels += sum(len(r["y"]) for r in batch[4])
            del loss, stats, batch
    assert nrows == learn.BATCH
    if any(p.grad is None for p in writer.parameters()):
        raise ValueError("Inactive branch")
    norm = torch.nn.utils.clip_grad_norm_(
        writer.parameters(), 1.0, error_if_nonfinite=True
    )
    grad = (
        base.digest({k: a.grad for k, a in writer.named_parameters()})
        if number == 1
        else None
    )
    op.step()
    a, b, q, h, pic, count = sums.tolist()
    if not all(map(math.isfinite, (a, b, q))):
        raise ArithmeticError("Nonfinite response loss")
    return dict(
        step=number,
        lr=lr,
        loss=a / nrows,
        nll=b,
        labels=labels,
        picture_nll=q,
        correct=int(h),
        pictures=int(count),
        pictures_right=int(pic),
        grad_norm=float(norm),
        gradient=grad,
    )


def group(fd, i, turns, split, net):
    return (
        cached(fd, i, j, k, turns, net.lm_head.weight.device)
        for j, k in enumerate(split)
    )
