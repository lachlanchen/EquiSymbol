"""Train a visual caption alphabet by summing all unobserved monotone alignments."""

from time import perf_counter
import sys
import math

import numpy as np
from safetensors.torch import save
import torch
from torch.nn import functional as F
from research.train_stream_corpus import energy
from . import study as s
from .study import c


def batch_loss(logits, targets):
    n, t, k = logits.shape
    lengths = (targets > 0).sum(1).cpu()
    # Keep the final blank path even if a request has no labelled fields.
    losses = F.ctc_loss(
        logits.log_softmax(-1).transpose(0, 1),
        targets,
        torch.full((n,), t, dtype=torch.long),
        lengths,
        blank=0,
        reduction="none",
        zero_infinity=False,
    )
    return losses.mean()


def main(pin):
    t, b = s.begin(
        "fit",
        s.R / "train.py",
        s.path("data"),
        "research/train_stream_corpus.py",
        gpu=True,
    )
    d = s.read("data", pin)
    assert s.N == d["examples"] and not s.M.exists()
    a = energy([0])
    torch.set_num_threads(1)
    torch.manual_seed(s.SEED)
    torch.cuda.set_per_process_memory_fraction(0.94, 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected a single device")
    model = s.m.Net().cuda().train()
    initial = c.digest(save(model.state_dict()))
    with np.load(c.check(s.DATA, d["training"]), allow_pickle=False) as f:
        x = torch.from_numpy(f["frames"]).cuda()
        y = torch.from_numpy(f["labels"]).cuda()
    assert x.shape == (s.N, s.m.HEIGHT, s.m.WIDTH) and y.shape == (s.N, 3)
    bs = 96
    epochs = 8
    steps = s.N // bs * epochs
    warm = 100
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.01, fused=True
    )
    trace = []
    idx = 0
    batches = torch.Generator().manual_seed(s.SEED)
    for epoch in range(epochs):
        start = perf_counter()
        order = torch.randperm(s.N, generator=batches)
        pieces = []
        for chunk in order.reshape(-1, bs):
            idx += 1
            lr = 0.002 * (
                idx / warm
                if idx <= warm
                else (
                    0.08
                    + 0.92 * (1 + math.cos(math.pi * (idx - warm) / (steps - warm))) / 2
                )
            )
            optimizer.param_groups[0]["lr"] = lr
            ids = chunk.cuda()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[ids])
            loss = batch_loss(logits, y[ids])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            optimizer.step()
            pieces.append(torch.stack((loss.detach(), norm.detach())))
        data = torch.stack(pieces).cpu()
        assert torch.isfinite(data).all()
        trace.append(
            dict(
                epoch=epoch + 1,
                loss=data[:, 0].mean().item(),
                norm=data[:, 1].mean().item(),
                step=idx,
                lr=lr,
                order=c.digest(order.numpy().tobytes()),
                seconds=perf_counter() - start,
            )
        )
        print(epoch + 1, trace[-1]["loss"], trace[-1]["seconds"], flush=True)
    model.eval()
    assert idx == steps
    state = c.install(
        s.M / "reader.safetensors",
        lambda out: out.write(save(model.cpu().state_dict())),
    )
    package = c.save(
        s.M / "reader.json", dict(format=1, captions=d["alphabet"], state=state)
    )
    restored = s.m.Reader.load(s.M, pin=package)
    assert all(
        torch.equal(v, restored.net.state_dict()[k])
        for k, v in model.state_dict().items()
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
        parameters=sum(p.numel() for p in model.parameters()),
        bytes=sum(p.stat().st_size for p in s.M.iterdir()),
        trace=trace,
        updates=idx,
        exposures=idx * bs,
        device=torch.cuda.get_device_name(0),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        samples=[a, end],
        joules=s.money(a, end),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
