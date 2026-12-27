"""Supervise an address in the photographed question and a list on one representation."""

import math
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save
from research.named_drawings.train import batch_loss
from research.train_stream_corpus import energy
from . import study as s
from .study import c


def focus_loss(points, uv):
    # Gaussian neighbourhood. Neighbouring windows can aim at the same crop.
    w = s.m.STEP
    horizontal = (
        uv[:, 0, None] - s.m.centre(torch.arange(points.shape[1], device=uv.device))
    ) / w
    vertical = (uv[:, 1, None] - 16.0) / w
    support = torch.softmax(-1.6 * horizontal.square(), 1)
    cost = -F.log_softmax(points[:, :, 0], 1)
    cost = cost + 4 * F.smooth_l1_loss(points[:, :, 1], horizontal, reduction="none")
    cost = cost + 4 * F.smooth_l1_loss(
        points[:, :, 2], vertical.expand_as(horizontal), reduction="none"
    )
    return (cost * support).sum(1).mean()


def main(pin):
    t, b = s.begin(
        "fit",
        s.R / "train.py",
        s.prior.R / "train.py",
        s.path("data"),
        "research/train_stream_corpus.py",
        gpu=True,
    )
    d = s.read("data", pin)
    assert s.N == d["examples"] == d["distinct"] and not s.M.exists()
    start = energy([0])
    torch.set_num_threads(1)
    torch.manual_seed(s.SEED)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.94, 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    net = s.m.Net().cuda().train()
    initial = c.digest(save(net.state_dict()))
    with np.load(c.check(s.DATA, d["training"]), allow_pickle=False) as f:
        frames, labels, points = (
            torch.from_numpy(f[k]).cuda() for k in ("frames", "labels", "xy")
        )
    assert (
        frames.shape == (s.N, 32, s.m.WIDTH)
        and labels.shape == (s.N, 3)
        and points.shape == (s.N, 2)
    )
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.001, weight_decay=0.01, fused=True
    )
    bs, epochs = 96, 8
    steps = s.N * epochs // bs
    idx = 0
    batches = torch.Generator().manual_seed(s.SEED)
    trace = []
    for epoch in range(epochs):
        tick = perf_counter()
        order = torch.randperm(s.N, generator=batches)
        samples = []
        for chunk in order.reshape(-1, bs):
            idx += 1
            lr = 0.002 * (
                idx / 128
                if idx <= 128
                else 0.06
                + 0.94 * (1 + math.cos(math.pi * (idx - 128) / (steps - 128))) / 2
            )
            optimizer.param_groups[0]["lr"] = lr
            ids = chunk.cuda()
            optimizer.zero_grad(set_to_none=True)
            names, focus = net(frames[ids])
            words = batch_loss(names, labels[ids])
            loc = focus_loss(focus, points[ids])
            loss = words + loc
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5, error_if_nonfinite=True
            )
            optimizer.step()
            samples.append(torch.stack([words.detach(), loc.detach(), norm.detach()]))
        stats = torch.stack(samples).cpu()
        assert torch.isfinite(stats).all()
        trace.append(
            dict(
                epoch=epoch + 1,
                step=idx,
                lr=lr,
                seconds=perf_counter() - tick,
                order=c.digest(order.numpy().tobytes()),
                sequence=stats[:, 0].mean().item(),
                location=stats[:, 1].mean().item(),
                norm=stats[:, 2].max().item(),
            )
        )
        print(epoch + 1, trace[-1], flush=True)
    assert idx == steps
    s.M.mkdir()
    net = net.eval().cpu()
    state = c.install(
        s.M / "reader.safetensors", lambda out: out.write(save(net.state_dict()))
    )
    package = c.save(
        s.M / "reader.json", dict(format="point-1", captions=d["alphabet"], state=state)
    )
    restored = s.m.Reader.load(s.M, pin=package)
    assert all(
        torch.equal(v, restored.net.state_dict()[k])
        for k, v in net.state_dict().items()
    )
    end = energy([0])
    s.publish(
        "fit",
        t,
        b,
        data=pin,
        state=state,
        package=package,
        initial=initial,
        parameters=sum(p.numel() for p in net.parameters()),
        bytes=sum(p.stat().st_size for p in s.M.iterdir()),
        trace=trace,
        updates=idx,
        exposures=idx * bs,
        device=torch.cuda.get_device_name(0),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        samples=[start, end],
        joules=s.prior.money(start, end),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
