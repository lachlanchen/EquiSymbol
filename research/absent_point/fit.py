"""Matched fits. Only the prediction of the null location differs."""

import math
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save
from research.named_drawings.train import batch_loss
from research.point_and_read.train import focus_loss
from research.train_stream_corpus import energy
from . import study as s
from .study import p, c


def locations(logits, coords, masked):
    """Same effective batch of visible sites, regardless of null training."""
    n = coords.shape[0]
    assert coords.shape == (n, 2, 2) and logits.shape == (n * 3, 256, 3)
    logits = logits.reshape(n, 3, 256, 3)
    visible = focus_loss(logits[:, :2].reshape(-1, 256, 3), coords.reshape(-1, 2))
    hidden = logits[:, 2]
    stop = -F.log_softmax(hidden[:, :, 0], 1)[:, -1].mean()
    stop = (
        stop
        + 4
        * F.smooth_l1_loss(
            hidden[:, -1, 1:], torch.zeros_like(coords[:, 0]), reduction="none"
        )
        .sum(-1)
        .mean()
    )
    return visible + masked * stop / 2, visible.detach(), stop.detach()


def initial(net):
    """Deterministic, independent of the safetensors metadata field order."""
    return {
        k: c.digest(v.detach().cpu().contiguous().numpy().tobytes())
        for k, v in net.state_dict().items()
    }


def main(name, pin):
    assert name in ("absence", "control")
    t, b = s.begin(
        name,
        s.R / "fit.py",
        p.R / "train.py",
        p.prior.R / "train.py",
        "research/train_stream_corpus.py",
        s.path("data"),
        gpu=True,
    )
    d = s.read("data", pin)
    root = s.M / name
    assert d["frames"] == s.N == 32768 and not root.exists()
    torch.set_num_threads(1)
    torch.manual_seed(s.SEED)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.94, 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    start = energy([0])
    model = p.m.Net().cuda().train()
    before = initial(model)
    with np.load(c.check(s.DATA, d["training"]), allow_pickle=False) as f:
        X, L, Y = (torch.from_numpy(f[k]).cuda() for k in ("frames", "labels", "xy"))
    assert (
        X.shape == (d["frames"], 3, 32, 2048)
        and L.shape == (s.N, 3)
        and Y.shape == (s.N, 2, 2)
    )
    epochs = 8
    groups = 32
    steps = epochs * s.N // groups
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    sampler = torch.Generator().manual_seed(s.SEED)
    history = []
    tick = 0
    for epoch in range(epochs):
        opened = perf_counter()
        order = torch.randperm(s.N, generator=sampler)
        stats = []
        for chunk in order.view(-1, groups):
            ids = chunk.cuda()
            tick += 1
            lr = 0.002 * (
                tick / 192
                if tick <= 192
                else 0.06
                + 0.94 * (1 + math.cos(math.pi * (tick - 192) / (steps - 192))) / 2
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            labels, points = model(X[ids].reshape(-1, 32, 2048))
            words = batch_loss(labels, L[ids].repeat_interleave(3, dim=0))
            loc, v, blank = locations(points, Y[ids], int(name == "absence"))
            loss = words + loc
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            opt.step()
            stats.append(torch.stack((words.detach(), v, blank, norm.detach())))
        samples = torch.stack(stats).cpu()
        assert torch.isfinite(samples).all()
        r = dict(
            epoch=epoch + 1,
            step=tick,
            lr=lr,
            seconds=perf_counter() - opened,
            order=c.digest(order.numpy().tobytes()),
            list_loss=samples[:, 0].mean().item(),
            visible=samples[:, 1].mean().item(),
            null=samples[:, 2].mean().item(),
            gradient=samples[:, 3].max().item(),
        )
        print(r, flush=True)
        history.append(r)
    assert tick == steps == 8192
    model = model.cpu().eval()
    root.mkdir(parents=True)
    state = c.install(
        root / "reader.safetensors", lambda f: f.write(save(model.state_dict()))
    )
    package = c.save(
        root / "reader.json",
        dict(format="point-1", captions=d["alphabet"], state=state),
    )
    restored = p.m.Reader.load(root, pin=package)
    assert all(
        torch.equal(v, restored.net.state_dict()[k])
        for k, v in model.state_dict().items()
    )
    stop = energy([0])
    s.publish(
        name,
        t,
        b,
        data=pin,
        state=state,
        package=package,
        initial=before,
        parameters=sum(x.numel() for x in model.parameters()),
        bytes=sum(f.stat().st_size for f in root.iterdir()),
        history=history,
        updates=tick,
        view_exposures=tick * groups * 3,
        visible_exposures=tick * groups * 2,
        device=torch.cuda.get_device_name(0),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        samples=[start, stop],
        joules=p.prior.money(start, stop),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
