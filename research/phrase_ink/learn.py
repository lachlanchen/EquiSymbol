"""Train on complete run trajectories with exact masking of padded continuations."""

from time import perf_counter
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F
from research.following_ink import batches, course as old
from . import study as s

ORDER = "choices.i32"
BATCH = "groups.i32"
WEIGHTS = "residual.safetensors"
LOG = "learning.jsonl.gz"
RATE = 6e-5
BINDINGS = (
    [s.R / (f + ".py") for f in ("bank", "course", "learn")]
    + [s.E / (f + ".py") for f in ("alphabet", "model", "restore", "write")]
    + [s.old.R / "batches.py", s.old.R / "course.py"]
)


def pack(data, rows, width, count, letters, device="cuda"):
    off = rows[:, old.OFFSET]
    start = rows[:, old.SOURCE]
    length = rows[:, old.TARGET]
    limits = start + length - 1
    assert limits.max() <= width and length.max() <= count and start.min() > 0
    i = np.arange(width, dtype=np.int64)[None]
    source = np.where(i < limits[:, None], i + off[:, None], -1)
    # Excluding the last target means no current answer leaks into its own context.
    ids = np.where(source >= 0, data[source], 0).astype(np.int64)
    r, j = np.nonzero(np.arange(count)[None] < length[:, None])
    read = start[r] - 1 + j
    labels = data[off[r] + read + 1].astype(np.int64)
    positions = r * width + read
    assert np.count_nonzero(labels == 0) == len(rows)
    return tuple(torch.from_numpy(v).to(device) for v in (ids, positions, labels))


def signature(net):
    h = sha256()
    for k, p in sorted(net.delta_state().items()):
        h.update(k.encode())
        h.update(p.numpy().tobytes())
    return h.hexdigest()


def optimizer(net):
    return torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=RATE,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
    )


def run(net, data, batch, opt=None, rate=RATE):
    train = opt is not None
    with torch.set_grad_enabled(train):
        ids, locations, targets = pack(data, *batch)
        if train:
            opt.zero_grad(set_to_none=True)
            for g in opt.param_groups:
                g["lr"] = rate
        scores = net(ids, locations)
        loss = F.cross_entropy(scores, targets)
        correct = scores.detach().argmax(-1).eq(targets).sum()
        if train:
            loss.backward()
            size = torch.nn.utils.clip_grad_norm_(
                [p for p in net.parameters() if p.requires_grad],
                1.0,
                error_if_nonfinite=True,
                foreach=True,
            )
            opt.step()
        else:
            size = loss.new_zeros(())
    return torch.stack(
        (loss.detach(), size, correct, correct.new_tensor(len(targets)))
    ).float()


def summary(history):
    raw = torch.stack(history).double().cpu().numpy()
    assert np.isfinite(raw).all()
    targets = int(raw[:, 3].sum())
    return dict(
        steps=len(raw),
        targets=targets,
        mean_nats=float(raw[:, 0] @ raw[:, 3] / targets),
        top=int(raw[:, 2].sum()),
        largest_gradient=float(raw[:, 1].max()),
    )


def replay(net, ix, data, cap):
    order, groups = batches.schedule(ix, cap, False)
    net.eval()
    history = [run(net, data, v) for v in batches.values(ix, order, groups)]
    return summary(history)


def fit(net, ix, data, order, groups):
    net.train()
    opt = optimizer(net)
    history = []
    start = perf_counter()
    for i, v in enumerate(batches.values(ix, order, groups)):
        state = run(net, data, v, opt, RATE * batches.times(i, len(groups)))
        history.append(state)
        if (i + 1) % 64 == 0 or i + 1 == len(groups):
            print(
                i + 1,
                len(groups),
                round(summary(history[-64:])["mean_nats"], 5),
                round(perf_counter() - start, 3),
                flush=True,
            )
    net.eval()
    result = summary(history)
    result["seconds"] = perf_counter() - start
    return torch.stack(history).cpu().tolist(), result


def records(history, groups):
    for j, (v, g) in enumerate(zip(history, groups.tolist(), strict=True)):
        yield dict(
            index=j + 1,
            batch=g,
            rate=RATE * batches.times(j, len(groups)),
            mean_nats=v[0],
            norm=v[1],
            correct=int(v[2]),
            targets=int(v[3]),
        )
