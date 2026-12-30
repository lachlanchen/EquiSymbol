"""Fit a source score using only consecutive visual dictionary addresses."""

from hashlib import sha256
import math
import sys
from time import perf_counter
import numpy as np
from safetensors.torch import load_file, save
import torch
from torch.nn import functional as F

from equisymbol.context_weights import Condition, PAD
from . import study as s, project
from .study import c

WEIGHTS = "condition.safetensors"
LOG = "course.npy"
EPOCHS = 6
BATCH = 96


def schedule(index, seed, check=False):
    valid = np.flatnonzero(index[:, 5] == int(check))
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(valid)
    batch = []
    for a in range(0, len(valid), 8192):
        group = shuffled[a : a + 8192]
        sorted_rows = group[np.argsort(index[group, 1], kind="stable")]
        batch.extend(sorted_rows[j : j + BATCH] for j in range(0, len(group), BATCH))
    rng.shuffle(batch)
    assert np.array_equal(np.sort(np.concatenate(batch)), valid)
    return batch


class Lesson:
    def __init__(self, doc, device):
        with np.load(s.file(doc, project.DATA), allow_pickle=False) as bank:
            self.index = bank["index"]
            self.values = torch.from_numpy(bank["marks"].astype("<i2")).to(device)
        self.device = device
        assert self.index.shape == (269983, 6)
        counts = np.bincount(self.index[self.index[:, 5] == 0, 4])
        assert len(counts) == 2 and counts.min() > 0
        self.balance = torch.tensor(
            counts.sum() / (2 * counts), device=device, dtype=torch.float32
        )
        self.range = torch.arange(4096, device=device)
        self.addresses = torch.tensor(self.index, dtype=torch.long, device=device)

    def take(self, ix):
        width = self.index[ix, 1].max()
        ask = self.index[ix, 3].max()
        p, n, q, m, label, _ = self.addresses.index_select(
            0, torch.as_tensor(ix, device=self.device)
        ).unbind(1)

        def view(starts, sizes, length):
            selected = self.range[: int(length)][None, :]
            valid = selected < sizes[:, None]
            address = (starts[:, None] + selected).masked_fill(~valid, 0)
            return self.values[address].long().masked_fill(~valid, PAD)

        return view(p, n, width), view(q, m, ask), label


def rate(i, n):
    a = (i + 1) / n
    if a <= 0.05:
        return 0.001 * a / 0.05
    return 0.00005 + 0.00095 * 0.5 * (1 + math.cos(math.pi * (a - 0.05) / 0.95))


@torch.inference_mode()
def counts(net, data):
    total = torch.zeros((2, 2), device=data.device, dtype=torch.long)
    for ix in schedule(data.index, s.SEED, True):
        p, q, label = data.take(ix)
        logit = net(p, q)
        assert torch.isfinite(logit).all()
        index = (2 * label + (logit > 0).long()).view(-1)
        total.view(-1).scatter_add_(0, index, torch.ones_like(label))
    assert int(total.sum()) == int(data.index[:, 5].sum())
    return total.cpu().tolist()


def main(source):
    now, b = s.begin(
        "fit",
        s.R / "fit.py",
        s.R / "project.py",
        project.CODE,
        s.path("project"),
        gpu=True,
    )
    doc = s.read("project", source)
    assert doc["verified"]
    board = s.energy.energy()
    torch.manual_seed(s.SEED)
    data = Lesson(doc, "cuda")
    plan = [schedule(data.index, s.SEED + epoch) for epoch in range(EPOCHS)]
    net = Condition().cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    total = sum(map(len, plan))
    log = torch.empty((total, 4), device="cuda")
    i = 0
    epochs = []
    torch.cuda.synchronize()
    start = perf_counter()
    for epoch, batches in enumerate(plan):
        duration = perf_counter()
        first = i
        for ix in batches:
            opt.param_groups[0]["lr"] = rate(i, total)
            opt.zero_grad(set_to_none=True)
            p, q, label = data.take(ix)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(p, q)
            weight = data.balance[label]
            per = F.binary_cross_entropy_with_logits(
                pred, label.float(), reduction="none"
            )
            loss = (weight * per).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            log[i, 0] = loss.detach() * len(ix)
            log[i, 1] = ((pred.detach() > 0) == label.bool()).sum()
            log[i, 2] = norm
            log[i, 3] = weight.sum()
            i += 1
            if i % 256 == 0 or i == 1:
                assert torch.isfinite(log[i - 1]).all()
                print(
                    "learn",
                    epoch + 1,
                    i,
                    total,
                    round(perf_counter() - start, 2),
                    round(float(loss.detach()), 5),
                    flush=True,
                )
        window = log[first:i].cpu().numpy()
        assert np.isfinite(window).all()
        order = np.concatenate(batches).astype("<u4")
        assert abs(float(window[:, 3].sum(dtype=float)) - len(order)) < 1
        epochs.append(
            dict(
                epoch=epoch + 1,
                visits=len(order),
                order=sha256(order.tobytes()).hexdigest(),
                loss=float(window[:, 0].sum(dtype=float) / len(order)),
                accuracy=float(window[:, 1].sum(dtype=float) / len(order)),
                max_gradient=float(window[:, 2].max()),
                seconds=perf_counter() - duration,
            )
        )
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    assert i == total and all(torch.isfinite(a).all() for a in net.parameters())
    net = net.eval().requires_grad_(False)
    proof = counts(net, data)
    state = {k: t.cpu() for k, t in net.state_dict().items()}
    record = log.cpu().numpy()
    files = {
        WEIGHTS: c.install(s.W / WEIGHTS, lambda fp: fp.write(save(state))),
        LOG: c.install(s.W / LOG, lambda fp: np.save(fp, record, allow_pickle=False)),
    }
    clone = Condition().eval().requires_grad_(False)
    clone.load_state_dict(
        load_file(str(s.file(dict(files=files), WEIGHTS))), strict=True
    )
    assert all(torch.equal(t, state[k]) for k, t in clone.state_dict().items())
    with torch.inference_mode():
        sample = data.take(plan[-1][-1])[:2]
        pred = net(*sample)
        rebuilt = clone.cuda()(*sample)
        assert torch.equal(pred, rebuilt) and torch.isfinite(pred).all()
    s.finish(
        "fit",
        now,
        b,
        board=board,
        source=source,
        files=files,
        seed=s.SEED,
        epochs=epochs,
        steps=i,
        matrix=proof,
        parameters=sum(x.numel() for x in net.parameters()),
        seconds=seconds,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
