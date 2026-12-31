"""Two training objectives on the exact same sequence of question pictures."""

import sys
from time import perf_counter
import torch
from safetensors.torch import save
from equisymbol.document_eye import history as m
from research.book_history import train as base
from research.stream_runtime import job
from . import study as s, attention
from .study import h, c


def train(name, frame, truth):
    start = base.energy([0])
    now = perf_counter()
    torch.manual_seed(h.SEED)
    net = m.Focus.continue_from()
    initial = c.digest(save(net.state_dict()))
    net = net.cuda()
    order = torch.Generator().manual_seed(h.SEED)
    opt = torch.optim.AdamW(
        net.parameters(), lr=base.rate(1), weight_decay=0.01, fused=True
    )
    curve = []
    i = 0
    for epoch in range(1, 5):
        clock = perf_counter()
        perm = torch.randperm(len(frame), generator=order)
        stats = []
        for row in perm.cuda().reshape(-1, base.BS):
            i += 1
            opt.param_groups[0]["lr"] = base.rate(i)
            opt.zero_grad(set_to_none=True)
            x = net(frame[row])
            y = truth[row]
            a = base.focus_loss(x, y)
            b = attention.score(x, y).mean()
            loss = a if name == "fixed" else (a + b) * 0.5
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            stats.append(
                torch.stack([loss.detach(), a.detach(), b.detach(), norm.detach()])
            )
        v = torch.stack(stats).cpu()
        assert torch.isfinite(v).all()
        curve.append(
            dict(
                epoch=epoch,
                order=c.digest(perm.numpy().tobytes()),
                step=i,
                mean=v[:, 0].mean().item(),
                fixed=v[:, 1].mean().item(),
                marginal=v[:, 2].mean().item(),
                max_norm=v[:, 3].max().item(),
                wall=perf_counter() - clock,
            )
        )
        print(name, epoch, curve[-1]["mean"], flush=True)
    assert i == base.UPDATES == 1536
    net.eval()
    with torch.inference_mode():
        check = [
            attention.observe(net(frame[j : j + 192]), truth[j : j + 192])
            for j in range(0, len(frame), base.HALF)
        ]
    state = net.cpu().state_dict()
    path = s.DEST / (name + ".safetensors")
    key = c.install(path, lambda fd: fd.write(save(state)))
    restored = m.Focus.load(path, key)
    assert all(torch.equal(state[k], v) for k, v in restored.state_dict().items())
    finish = base.energy([0])
    return dict(
        initial=initial,
        state=key,
        path=str(path),
        wall=perf_counter() - now,
        samples=[start, finish],
        joules=base.money(start, finish),
        bytes=path.stat().st_size,
        parameters=sum(x.numel() for x in net.parameters()),
        curve=curve,
        examples=len(frame),
        exposures=base.BS * i,
        diagnostic=check,
    )


def main(pin):
    assert pin == s.PLAN
    t, b = s.start(
        "fit",
        h.path("lessons"),
        h.path("fit"),
        h.R / "train.py",
        h.R / "lessons.py",
        h.V / "point_and_read.py",
        s.R / "attention.py",
        s.R / "train.py",
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        "research/stream_runtime.py",
        "research/point_and_read/train.py",
        "models/glyph-stream/point-and-read/reader.json",
        "models/glyph-stream/point-and-read/reader.safetensors",
    )
    plan = h.read("lessons", s.PRIOR["lessons"])
    stock = h.read("fit", s.PRIOR["fit"])
    assert (
        plan["review"] == s.PRIOR["review"] and stock["lessons"] == s.PRIOR["lessons"]
    )
    assert not any((s.DEST / (k + ".safetensors")).exists() for k in s.NEW)
    s.DEST.mkdir(exist_ok=True, parents=True)
    with job(0.88) as device:
        assert device.world == torch.cuda.device_count() == 1
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
        a = base.energy([0])
        part = [base.batch(plan, k) for k in base.COURSES]
        frames, uv = [torch.cat(x) for x in zip(*part, strict=True)]
        del part
        assert len(frames) == len(uv) == 36864
        models = {k: train(k, frames, uv) for k in s.NEW}
        f, g = models.values()
        assert f["initial"] == g["initial"] == stock["models"]["single"]["initial"]
        assert f["parameters"] == g["parameters"] == 283807 and f["state"] != g["state"]
        assert [r["order"] for r in f["curve"]] == [r["order"] for r in g["curve"]]
        end = base.energy([0])
        usage = device.usage()
        assert torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
    s.end(
        "fit",
        t,
        b,
        models=models,
        sources=s.PRIOR["lessons"],
        batch=base.BS,
        seed=h.SEED,
        usage=usage,
        samples=[a, end],
        joules=base.money(a, end),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
