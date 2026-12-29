"""Two matched adaptations of the old visual pointer with frozen lesson order."""

from math import pi, cos
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from safetensors.torch import save
import torch

from research.point_and_read.train import focus_loss
from research.named_drawings.study import money
from research.train_stream_corpus import energy
from equisymbol.document_eye import history as m
from . import study as h
from .study import c
from .lessons import HALF, COURSES

BS, EPOCHS = 96, 6
UPDATES = 2 * HALF * EPOCHS // BS
DEST = Path("models/glyph-stream/book-history")


def rate(idx):
    if idx < 1 or idx > UPDATES:
        raise ValueError("Step outside recipe")
    return 0.0008 * (
        idx / 64
        if idx <= 64
        else 0.1 + 0.9 * (1 + cos(pi * (idx - 64) / (UPDATES - 64))) / 2
    )


def batch(plan, name):
    with np.load(h.file(plan, name + ".npz"), allow_pickle=False) as data:
        frames, xy = data["frames"], data["xy"]
    assert frames.shape == (HALF, 32, 2048) and frames.dtype == np.uint8
    assert xy.shape == (HALF, 2) and xy.dtype == np.float32 and np.isfinite(xy).all()
    return torch.from_numpy(frames).cuda(), torch.from_numpy(xy).cuda()


def train(plan, name, first):
    a = energy([0])
    begin = perf_counter()
    torch.manual_seed(h.SEED)
    net = m.Focus.continue_from()
    initial = c.digest(save(net.state_dict()))
    net = net.cuda()
    second = batch(plan, name)
    frames = torch.cat((first[0], second[0]))
    truth = torch.cat((first[1], second[1]))
    del second
    order = torch.Generator().manual_seed(h.SEED)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=rate(1), weight_decay=0.01, fused=True
    )
    trace = []
    idx = 0
    for epoch in range(1, EPOCHS + 1):
        t = perf_counter()
        perm = torch.randperm(len(frames), generator=order)
        stats = []
        for step in perm.cuda().reshape(-1, BS):
            idx += 1
            optimizer.param_groups[0]["lr"] = rate(idx)
            optimizer.zero_grad(set_to_none=True)
            logits = net(frames[step])
            loss = focus_loss(logits, truth[step])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            stats.append(torch.stack([loss.detach(), norm.detach()]))
        x = torch.stack(stats).cpu()
        assert torch.isfinite(x).all()
        trace.append(
            dict(
                epoch=epoch,
                step=idx,
                rate=rate(idx),
                order=c.digest(perm.numpy().tobytes()),
                mean=x[:, 0].mean().item(),
                max_norm=x[:, 1].max().item(),
                elapsed=perf_counter() - t,
            )
        )
        print(name, epoch, trace[-1]["mean"], trace[-1]["elapsed"], flush=True)
    assert idx == UPDATES
    path = DEST / (name + ".safetensors")
    state = net.eval().cpu().state_dict()
    pin = c.install(path, lambda fd: fd.write(save(state)))
    restored = m.Focus.load(path, pin)
    for k, v in restored.state_dict().items():
        assert torch.equal(v, state[k])
    b = energy([0])
    return dict(
        initial=initial,
        state=pin,
        path=str(path),
        parameters=sum(x.numel() for x in net.parameters()),
        trace=trace,
        steps=idx,
        bytes=path.stat().st_size,
        examples=len(frames),
        exposures=idx * BS,
        wall=perf_counter() - begin,
        joules=money(a, b),
        samples=[a, b],
    )


def main(lessons):
    tick, bind = h.begin(
        "fit",
        h.path("lessons"),
        h.R / "train.py",
        h.R / "lessons.py",
        h.S / "history.py",
        h.V / "point_and_read.py",
        "models/glyph-stream/point-and-read/reader.json",
        "models/glyph-stream/point-and-read/reader.safetensors",
        "research/point_and_read/train.py",
        "research/named_drawings/study.py",
        "research/train_stream_corpus.py",
        gpu=True,
    )
    plan = h.read("lessons", lessons)
    assert all(plan["parts"][k]["count"] == HALF for k in COURSES)
    assert all(not (DEST / (name + ".safetensors")).exists() for name in COURSES[1:])
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.88, 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    start = energy([0])
    first = batch(plan, "common")
    models = {name: train(plan, name, first) for name in COURSES[1:]}
    x, y = models.values()
    assert x["initial"] == y["initial"] and x["state"] != y["state"]
    assert [z["order"] for z in x["trace"]] == [z["order"] for z in y["trace"]]
    end = energy([0])
    h.publish(
        "fit",
        tick,
        bind,
        lessons=lessons,
        seed=h.SEED,
        batch=BS,
        epochs=EPOCHS,
        base=m.BASE_PIN,
        models=models,
        device=torch.cuda.get_device_name(0),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        samples=[start, end],
        joules=money(start, end),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
