"""Train only the positive relation factors on the original private strips."""

import sys
import math
from time import perf_counter
from safetensors.torch import save
import torch
from torch.nn import functional as F
from equisymbol.document_eye import history as m, subject_gate as v
from research.book_history import train as prior
from research.stream_runtime import job
from . import study as s
from .study import h, c

COURSE = "58a00ca7a80efe9c72dabf3c0cb8dcedca05964ec5c51d4c2338d0b8f6f3b414"
BATCH = 96
SIZE = 12288
EPOCHS = 6
UPDATES = 2304


def rate(i):
    if not 1 <= i <= UPDATES:
        raise ValueError("Step")
    return 0.002 * (
        i / 96
        if i <= 96
        else 0.1 + 0.45 * (1 + math.cos(math.pi * (i - 96) / (UPDATES - 96)))
    )


def train(frame, stock):
    torch.manual_seed(s.SEED)
    model = m.Focus.load(stock["path"], stock["state"]).cuda()
    assert not any(p.requires_grad for p in model.parameters())
    gate = v.Gate()
    initial = c.digest(save(gate.state_dict()))
    gate = gate.cuda()
    order = torch.Generator().manual_seed(s.SEED)
    opt = torch.optim.AdamW(
        gate.parameters(), lr=rate(1), weight_decay=0.01, fused=True
    )
    y = (torch.arange(len(frame), device=frame.device) >= 2 * SIZE).float()
    pos = torch.tensor(2.0, device=frame.device)
    trace = []
    bins = torch.zeros((2, v.STEPS // 8 + 1), device=frame.device, dtype=torch.int64)
    t = perf_counter()
    i = 0
    for epoch in range(EPOCHS):
        tick = perf_counter()
        perm = torch.randperm(len(frame), generator=order)
        assert torch.equal(perm.sort().values, torch.arange(len(frame)))
        stats = []
        for row in perm.cuda().reshape(-1, BATCH):
            i += 1
            opt.param_groups[0]["lr"] = rate(i)
            opt.zero_grad(set_to_none=True)
            x = frame[row]
            active = v.eligible(x)
            label = y[row]
            if not epoch:
                bins.index_put_(
                    (label.long(), active.sum(1) // 8),
                    torch.ones_like(row),
                    accumulate=True,
                )
            z = gate(v.fields(model, x), active)
            loss = F.binary_cross_entropy_with_logits(z, label, pos_weight=pos)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                gate.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            stats.append(
                torch.stack(
                    (loss.detach(), norm.detach(), ((z > 0) == label).float().sum())
                )
            )
        a = torch.stack(stats).cpu()
        assert a.isfinite().all()
        trace.append(
            dict(
                pass_no=epoch,
                steps=i,
                permutation=c.digest(perm.numpy().tobytes()),
                wall=perf_counter() - tick,
                mean=a[:, 0].mean().item(),
                norm=a[:, 1].max().item(),
                online_correct=int(a[:, 2].sum()),
                rate=rate(i),
            )
        )
        print(epoch, i, trace[-1]["mean"], trace[-1]["online_correct"], flush=True)
    fit = perf_counter() - t
    assert (
        i == UPDATES
        and len(frame) == 3 * SIZE
        and bins.sum(1).tolist() == [2 * SIZE, SIZE]
    )
    base = m.Focus.load(stock["path"], stock["state"])
    assert all(
        torch.equal(val.cpu(), base.state_dict()[k])
        for k, val in model.state_dict().items()
    )
    path = s.DEST / "relation.safetensors"
    weights = gate.eval().cpu().state_dict()
    key = c.install(path, lambda fd: fd.write(save(weights)))
    saved = v.Gate.load(path, key)
    assert initial != key and all(
        torch.equal(x, saved.state_dict()[k]) for k, x in weights.items()
    )
    return dict(
        state=key,
        path=str(path),
        curve=trace,
        parameters=sum(p.numel() for p in gate.parameters()),
        bins=bins.cpu().tolist(),
        bytes=path.stat().st_size,
        initial=initial,
        seconds=fit,
    )


def main(panel):
    t, b = s.start(
        "fit",
        s.NET,
        s.path("panel"),
        s.R / "train.py",
        c.check(s.BASE / "course.md", COURSE),
        h.path("fit"),
        h.path("lessons"),
        h.R / "lessons.py",
        h.R / "train.py",
        h.S / "history.py",
        h.V / "point_and_read.py",
        "research/stream_runtime.py",
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        "research/point_and_read/train.py",
    )
    release = s.read("panel", panel)
    assert release["earlier"] == 960 and release["prior"] == s.OLD
    plan = h.read("lessons", s.OLD["lessons"])
    stock = h.read("fit", s.OLD["fit"])
    assert stock["lessons"] == s.OLD["lessons"] and tuple(prior.COURSES) == (
        "common",
        "single",
        "pair",
    )
    assert all(plan["parts"][k]["count"] == SIZE for k in prior.COURSES)
    assert all(c.check(x["path"], x["state"]) for x in stock["models"].values())
    s.DEST.mkdir(exist_ok=True, parents=True)
    with job(0.88) as device:
        assert device.world == torch.cuda.device_count() == 1
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        before = prior.energy([0])
        x = torch.cat([prior.batch(plan, k)[0] for k in prior.COURSES])
        model = train(x, stock["models"]["single"])
        after = prior.energy([0])
        usage = device.usage()
        p = torch.cuda.get_device_properties(0)
        assert torch.cuda.max_memory_allocated() <= p.total_memory * 0.88
    s.end(
        "fit",
        t,
        b,
        panel=panel,
        model=model,
        collections=list(prior.COURSES),
        bank=s.OLD["fit"],
        size=SIZE * 3,
        epochs=EPOCHS,
        updates=UPDATES,
        batch=BATCH,
        seed=s.SEED,
        usage=usage,
        samples=[before, after],
        joules=prior.money(before, after),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
