"""Predict the source of each written piece. Compare equal-cost visual targets."""

from pathlib import Path
from copy import deepcopy
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from equisymbol.visual_dialogue.written_evidence import Projection
from equisymbol.visual_dialogue.visual_quote import center
from research.stream_runtime import job
from research.visual_dialogue import learn
from research.follow_ink import project, machine as m
from research.visual_quote import fit as oldfit

from .study import ARMS, PREFIX, PROJECT, R, E, W, c, f, old, start, receipt, seal


def gather(rows, lengths, width):
    """One flat teacher row per decision. End positions carry no loss."""
    cycle = np.arange(int(lengths.max()), dtype=np.int64)
    loc = np.zeros((len(rows), len(cycle)), dtype=np.int64)
    labels = np.zeros((int(lengths.sum()), width), dtype=np.float32)
    at = 0
    for i, (row, k) in enumerate(zip(rows, lengths.tolist(), strict=True)):
        if k != len(row["y"]) or k < 2 or len(row["locations"]) + 1 != k:
            raise ValueError("Lost content position")
        loc[i] = at + np.minimum(cycle, k - 1)
        cells = row["student"]["planes"][0]["n"]
        for idx, weights in enumerate(row["locations"]):
            for j, v in weights:
                if not 0 <= j < cells <= width or not 0 < v <= 1:
                    raise ValueError("Unrecognized position")
                labels[at + idx, j] += v
        if not np.allclose(labels[at : at + k - 1].sum(axis=-1), 1, atol=5e-6, rtol=0):
            raise ArithmeticError("Non-unit distribution")
        at += k
    return torch.from_numpy(loc).view(-1, 4, len(cycle)), torch.from_numpy(labels)


def losses(model, queries, features, valid, teacher):
    # All padding rows and the terminal decision are zero. An item with twice
    # as many answer pieces keeps the same influence over the training step.
    active = (teacher.sum(-1) > 0).float()
    weight = active / active.sum(-1, keepdim=True).clamp_min(1)
    logp = model(queries, features, valid)
    logp = logp.masked_fill(~valid[:, None, None, :], 0)
    kl = (teacher * (teacher.clamp_min(1.0e-30).log() - logp)).sum(-1)
    pred = logp.masked_fill(~valid[:, None, None, :], -torch.inf).exp()
    delta = (pred - teacher).flatten(1, 2) @ features
    latent = delta.square().mean(-1).view_as(weight)
    mode = (teacher.gather(-1, pred.argmax(-1, keepdim=True)).squeeze(-1) > 0).float()
    return torch.stack([(x * weight).sum(-1).mean() for x in (kl, latent, mode)])


def prepare(q, prefix, device):
    p = W / "queries.safetensors"
    c.check(p, q["file"])
    memo = load_file(p)
    rows = project.Bank(prefix["projection"]).rows
    (prior, _, target, valid), cache = oldfit.project_once(prefix, device)
    if memo["states"].shape != (108204, 2048) or memo["states"].dtype != torch.bfloat16:
        raise ValueError("Wrong state array")
    loc, labels = gather(rows, memo["lengths"], prior.shape[1])
    loc, labels = loc.to(device), labels.to(device)
    values = memo["states"].to(device)
    # The earlier training allocation is the mean of our piecewise addresses.
    for start_at in range(0, len(prior), 128):
        idx = loc[start_at : start_at + 128, :, :-1]
        t = labels[idx]
        avg = t.sum(2) / (t.sum(-1) > 0).float().sum(2, keepdim=True)
        if not torch.allclose(
            avg, target[start_at : start_at + 128], atol=5e-6, rtol=0
        ):
            raise ValueError("Original token addresses changed")
    return (prior, values, loc, labels, valid), cache


def fit(bank, folder, device):
    prior, values, loc, labels, valid = bank
    torch.manual_seed(old.SEED)
    base = Projection()
    models = {
        name: (Projection(paired=False) if name == "before" else deepcopy(base)).to(
            device
        )
        for name in ARMS
    }
    opts = {
        k: torch.optim.AdamW(
            m.parameters(),
            lr=oldfit.rate(1),
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=True,
        )
        for k, m in models.items()
    }
    initial = {k: learn.digest(net.state_dict()) for k, net in models.items()}
    if initial["address"] != initial["across"]:
        raise ValueError("Unpaired initialization")
    perm = oldfit.order(len(prior))
    if perm.shape != (3472, 8):
        raise ArithmeticError("Incorrect number of updates")
    plan = c.digest(perm.astype("<u4").tobytes())
    updates = torch.from_numpy(perm).to(device)
    logs = []
    start_at = m.now()
    for step, ids in enumerate(updates.unbind(), 1):
        lr = oldfit.rate(step)
        mask = valid.index_select(0, ids)
        h = center(prior.index_select(0, ids), mask)
        positions = loc.index_select(0, ids)
        q = values[positions]
        y = labels[positions[:, :, :-1]]
        line = dict(step=step, lr=lr)
        for k, model in models.items():
            opt = opts[k]
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss = losses(model, q, h, mask, y)
            objective = loss[0] if k == "address" else loss[0] + loss[1]
            objective.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            metrics = [*loss.detach().tolist(), grad.item()]
            if not np.isfinite(metrics).all():
                raise ArithmeticError("Invalid update")
            line[k] = metrics
        logs.append(line)
        if step % 434 == 0:
            print(
                "epoch",
                step // 434,
                {k: np.mean([x[k] for x in logs[-434:]], 0).round(4) for k in ARMS},
                flush=True,
            )
    elapsed = m.now() - start_at
    params = {
        k: sum(t.numel() for t in head.parameters()) for k, head in models.items()
    }
    if params != dict(before=262144, address=393216, across=393216):
        raise ValueError("Parameter budget")
    files = {}
    for k, net in models.items():
        path = folder / (k + ".safetensors")
        save_file({a: b.detach().cpu() for a, b in net.state_dict().items()}, path)
        files[k] = c.sha(path)
        check = Projection.restore(path, files[k], device, paired=k != "before")
        if learn.digest(check.state_dict()) != learn.digest(net.state_dict()):
            raise ArithmeticError("Save/restore failed")
    return dict(
        files=files,
        initial=initial,
        parameters=params,
        order_sha=plan,
        updates_each=len(logs),
        seconds=elapsed,
    ), logs


def run(pin):
    tick = start("fit", 20)
    q = receipt("queries", pin)
    prev = old.receipt("fit", PROJECT)
    prefix = f.receipt("prefix", PREFIX)
    if q["prefix"] != PREFIX or q["decisions"] != 108204 or prev["prefix"] != PREFIX:
        raise ValueError("Wrong queries")
    dest = W / "weights"
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=W) as tmp, job(0.78) as service:
        folder = Path(tmp) / "weights"
        folder.mkdir()
        if len(service.gpus) != 1:
            raise ValueError("One GPU")
        torch.set_float32_matmul_precision("highest")
        before = m.sample(service.gpus[0])
        a = m.now()
        cache, items = prepare(q, prefix, service.device)
        seconds = m.now() - a
        mid = m.sample(service.gpus[0])
        out, logs = fit(cache, folder, service.device)
        after = m.sample(service.gpus[0])
        peak = torch.cuda.max_memory_allocated()
        if peak > 19 << 30:
            raise MemoryError("GPU ceiling")
        if out["order_sha"] != prev["order"]:
            raise ValueError("Schedule changed")
        folder.rename(dest)
    ledger = c.rows(E / "training.jsonl.gz", logs)
    seal(
        "fit",
        tick,
        [
            R / "train.py",
            E / "queries.json",
            old.R / "fit.py",
            old.E / "fit.json",
            f.E / "prefix.json",
            *q["bindings"],
        ],
        queries=pin,
        rows=ledger,
        prepare_s=seconds,
        cache=items,
        peak=peak,
        meters=[before, mid, after],
        prepare_j=m.consumed(before, mid),
        fit_j=m.consumed(mid, after),
        **out,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
