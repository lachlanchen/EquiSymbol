"""Learn a visual query-to-heading relation. Only terminal weights are retained."""

from math import cos, pi
import sys

import numpy as np
from safetensors.torch import save
import torch
from torch.nn import functional as F

from research.visual_dialogue import device
from .prepare import PRE, W, E, TRACE, R, INPUT, N, SEED, glance, pinned, c

FIT = E / "fit.json"
LOG = E / "updates.jsonl.gz"
WEIGHTS = W / "vision.safetensors"
BATCH = 64
EPOCHS = 16


def check(pin):
    p = c.read(PRE, pin)
    if p["bindings"] != pinned(p["method"]) or p["questions"] != N * 4096:
        raise ValueError("Unverified teaching images")
    c.check(TRACE, p["ledger"])
    c.check(INPUT, p["input"])
    return {
        **p["bindings"],
        str(PRE): pin,
        **c.pins([R / "fit.py", *device.DEVICE_CODE]),
    }


def rate(step, total):
    if not 0 < step <= total:
        raise ValueError("Step outside schedule")
    warm = 384
    return 0.002 * (
        step / warm
        if step <= warm
        else 0.025 + 0.4875 * (1 + cos(pi * (step - warm) / (total - warm)))
    )


class Photographs:
    def __init__(self, device):
        with np.load(INPUT, allow_pickle=False) as z:
            wh = z["wh"].astype(np.int64)
            self.size = len(wh)
            self.dim = tuple(wh.max(0))
            self.wh = torch.tensor(wh, device=device)
            starts = np.concatenate(([0], np.cumsum(wh.prod(1))))
            self.flat = torch.from_numpy(z["x"]).to(device)
            self.keys = torch.from_numpy(z["k"]).to(device).unsqueeze(1).float() / 255
            self.targets = torch.from_numpy(z["y"]).to(device).float()
        assert starts[-1] == self.flat.numel() and self.size == 4096 * N
        self.starts = torch.tensor(starts[:-1], device=device)

    def batch(self, index, dy, dx, h, w):
        device = index.device
        hh, ww = self.wh[index].unsqueeze(2).unsqueeze(3).unbind(1)
        y = torch.arange(h, device=device)[None, :, None] - dy[:, None, None]
        x = torch.arange(w, device=device)[None, None, :] - dx[:, None, None]
        real = (y >= 0) & (x >= 0) & (y < hh) & (x < ww)
        positions = self.starts[index, None, None] + y * ww + x
        gathered = self.flat[positions.masked_fill(~real, 0)]
        return gathered.masked_fill(~real, 0).unsqueeze(1).float() / 255


def optimize(job, network, rng, log):
    d = job.device
    data = Photographs(d)
    net = network.to(d, memory_format=torch.channels_last)
    op = torch.optim.AdamW(
        net.parameters(), lr=0.002, betas=(0.9, 0.99), weight_decay=0.02, fused=True
    )
    total = data.size // BATCH * EPOCHS
    loss_weight = data.keys.new_tensor(4.0)
    h, w = data.dim
    h, w = 32 * ((h + 39) // 32), 64 * ((w + 71) // 64)
    step = 0
    for epoch in range(EPOCHS):
        for indexes in rng.permutation(data.size).reshape(-1, BATCH):
            step += 1
            idx = torch.tensor(indexes, device=d)
            dy, dx = torch.randint(0, 9, (2, BATCH), device=d)
            x = data.batch(idx, dy, dx, h, w)
            contrast = 0.8 + torch.rand((len(idx), 1, 1, 1), device=d) * 0.3
            request = (x * contrast).clamp_(0, 1)
            target = data.targets[idx]
            lr = rate(step, total)
            for group in op.param_groups:
                group["lr"] = lr
            op.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = net(request, data.keys).float()
            loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=loss_weight
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            op.step()
            exact = ((logits.detach() > 0) == (target > 0)).all(1).sum()
            metrics = torch.stack((loss.detach(), norm, exact)).tolist()
            log.append(
                dict(
                    epoch=epoch + 1,
                    step=step,
                    ids=indexes.tolist(),
                    lr=lr,
                    loss=metrics[0],
                    norm=metrics[1],
                    exact=int(metrics[2]),
                )
            )
        tail = log[-(data.size // BATCH) :]
        print(
            "epoch",
            epoch + 1,
            round(np.mean([x["loss"] for x in tail]), 6),
            sum(x["exact"] for x in tail),
            flush=True,
        )
    assert step == total


def run(training):
    clock = c.start()
    if any(p.exists() for p in (FIT, WEIGHTS, LOG)):
        raise FileExistsError(FIT)
    files = check(training)
    torch.manual_seed(SEED)
    net = glance.Glance()
    steps = []
    with device.job(0.76) as job:
        assert tuple(job.gpus) == (0,)
        initial = device.energy(job.gpus)
        start = device.tick()
        optimize(job, net, np.random.default_rng(SEED), steps)
        elapsed = device.tick() - start
        final = device.energy(job.gpus)
        peak = torch.cuda.max_memory_allocated()
        assert peak <= 19 << 30
        usage = dict(
            device=torch.cuda.get_device_name(),
            seconds=elapsed,
            joules=device.difference(initial, final),
            initial=initial,
            final=final,
            peak=peak,
        )
        net = net.eval().cpu()
    state = {k: v.contiguous() for k, v in net.state_dict().items()}
    assert all(torch.isfinite(v).all() for v in state.values())
    c.verify(files)
    weights = c.install(WEIGHTS, lambda f: f.write(save(state)))
    check_model = glance.Reader.load(WEIGHTS, weights)
    assert all(
        torch.equal(v, check_model.net.state_dict()[k]) for k, v in state.items()
    )
    params = {
        str(k): sum(p.numel() for p in m.parameters()) for k, m in net.named_children()
    }
    report = dict(
        bindings=files,
        training=training,
        seed=SEED,
        weights=weights,
        parameters=params,
        bytes=WEIGHTS.stat().st_size,
        steps=len(steps),
        epochs=EPOCHS,
        exposures=len(steps) * BATCH,
        updates=c.rows(LOG, steps),
        usage=usage,
        cost=c.cost(clock),
    )
    print("fit", c.save(FIT, report), len(steps), params, usage["seconds"], flush=True)


def authenticated(path):
    info = c.read(FIT, path)
    c.verify(info["bindings"])
    c.check(WEIGHTS, info["weights"])
    c.check(LOG, info["updates"])
    return info


if __name__ == "__main__":
    run(*sys.argv[1:])
