"""One controlled run from a fresh paired convolutional initialization."""

from __future__ import annotations
from hashlib import sha256
import math
import sys
from time import perf_counter
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from radial.stream_script_ink import Ink, ARMS
from research import prepare_stream_script_ink as plan
from research.stream_script_ink_data import Batch
from research.stream_runtime import job, atomic_state
from research.train_stream_corpus import energy
from research.stream_legend import read, write, sha
from research.emit_stream_excerpts import bound

SCRIPT = "research/train_stream_script_ink.py"
STEP = plan.STEPS
SEED = 125401


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Require one of the two registered arms")
    return plan.HERE / (arm + "-fit.json"), plan.PRIVATE / (arm + ".safetensors")


def fixed(pin):
    doc = plan.verify(pin)
    sources = (
        SCRIPT,
        plan.SCRIPT,
        "radial/stream_script_ink.py",
        "radial/glyph_line.py",
        "radial/stream_reading_layer.py",
        "research/stream_script_ink_data.py",
        "research/train_stream_sign.py",
        "research/stream_runtime.py",
        "research/train_stream_corpus.py",
        "research/emit_stream_excerpts.py",
    )
    return doc, dict(material=pin, files={k: sha(k) for k in sources})


def check(arm, pin):
    out, path = paths(arm)
    if not __debug__ or not pin or sha(out) != pin:
        raise ValueError("Use the terminal receipt")
    r = read(out)
    data, b = fixed(r["bindings"]["material"])
    assert r["steps"] == STEP and r["weights"] == sha(path) and b == r["bindings"]
    assert r["parameters"] == Ink(arm).sizes() and r["arm"] == arm and not r["cost"]["swap"]
    assert r["exposures"] == data["exposures"] and r["seed"] == SEED
    return r


def networks(dense, field):
    a, b = [check(arm, h) for arm, h in zip(ARMS, (dense, field))]
    for name in ("initial", "draws", "deformations", "bindings", "exposures", "order", "steps", "seed"):
        assert a[name] == b[name], name
    return a, b


def rate(i):
    return 0.0024 * min(i / 1024, 0.52 + 0.48 * math.cos(max(i - 1024, 0) * math.pi / (STEP - 1024)))


def mark(values):
    return sha256(values.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def setup(arm):
    torch.manual_seed(SEED)
    net = Ink(arm)
    initial = {k: mark(v) for k, v in net.state_dict().items() if k != "table"}
    return net, initial


def learn(arm, pin):
    start = perf_counter()
    out, path = paths(arm)
    temp = path.with_suffix(".partial")
    progress = path.with_suffix(".resume.pt")
    if out.exists() or path.exists() or temp.exists():
        raise FileExistsError("Keep the previous state")
    data, bind = fixed(pin)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    with job(0.76) as dev:
        assert (
            dev.world == 1 and "4090" in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
        )
        power = energy(dev.gpus)
        reader = Batch(data, dev.device)
        net, initial = setup(arm)
        net.train().to(dev.device, memory_format=torch.channels_last)
        opt = torch.optim.AdamW(
            net.parameters(), lr=rate(1), betas=(0.9, 0.96), fused=True, weight_decay=0.025
        )
        torch.cuda.manual_seed(SEED + 1)
        k = 0
        history = []
        checks = []
        elapsed = 0.0
        sessions = []
        if progress.exists():
            p = torch.load(progress, map_location="cpu", weights_only=True)
            assert p["arm"] == arm and p["bindings"] == bind and p["initial"] == initial
            net.load_state_dict(p["net"], strict=True)
            opt.load_state_dict(p["opt"])
            torch.cuda.set_rng_state(p["random"])
            k = p["step"]
            history = p["history"]
            checks = p["checks"]
            elapsed = p["elapsed"]
            sessions = p["sessions"]
            reader.draws.update(reader.ids[:k])
            assert p["used"] == reader.draws.hexdigest()
            del p
        results = torch.zeros(7, device=dev.device)
        torch.cuda.synchronize()
        ready = perf_counter()
        print("ready", arm, k, net.sizes(), ready - start, flush=True)
        last = k
        for i in range(k + 1, STEP + 1):
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = rate(i)
            x, y, t = reader(i - 1)
            if i in (1, 2, 16, 256) or i % 2048 == 0:
                checks.append([i, mark(x), mark(y), mark(t), mark(torch.cuda.get_rng_state())])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, style = net(x)
                names = F.cross_entropy(logits, y)
                origins = F.cross_entropy(style, t)
                loss = names + 0.5 * origins
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            with torch.no_grad():
                accurate = (logits.argmax(1) == y).float()
                results += torch.stack(
                    [
                        names,
                        origins,
                        norm,
                        (style.argmax(1) == t).float().mean(),
                        accurate[:128].mean(),
                        accurate[128:256].mean(),
                        accurate[256:].mean(),
                    ]
                )
            if i in (8, 32, 128) or i % 256 == 0:
                avg = (results / (i - last)).tolist()
                duration = perf_counter() - ready + elapsed
                if not all(map(math.isfinite, avg)) or duration > 10800:
                    raise ArithmeticError("Check training health and time")
                history.append(
                    dict(
                        step=i,
                        seconds=duration,
                        lr=rate(i),
                        label=avg[0],
                        origin=avg[1],
                        norm=avg[2],
                        accuracy_style=avg[3],
                        accuracy_by_type=avg[4:],
                    )
                )
                print(
                    arm,
                    i,
                    *[round(v, 4) for v in avg],
                    round(i * plan.BATCH / duration),
                    round(duration, 2),
                    flush=True,
                )
                results.zero_()
                last = i
                if i % 4096 == 0 and i < STEP:
                    atomic_state(
                        progress,
                        dict(
                            arm=arm,
                            net=net.state_dict(),
                            opt=opt.state_dict(),
                            random=torch.cuda.get_rng_state(),
                            step=i,
                            history=history,
                            checks=checks,
                            initial=initial,
                            elapsed=duration,
                            bindings=bind,
                            used=reader.draws.hexdigest(),
                            sessions=sessions
                            + [dict(first=k + 1, last=i, start=power, end=energy(dev.gpus))],
                        ),
                    )
        sessions.append(dict(first=k + 1, last=STEP, start=power, end=energy(dev.gpus)))
        assert reader.draws.hexdigest() == sha256(reader.ids).hexdigest()
        assert sum(s["last"] - s["first"] + 1 for s in sessions) == STEP
        state = {k: v.cpu().contiguous() for k, v in net.state_dict().items()}
        assert all(v.isfinite().all() for v in state.values())
        save_file(state, str(temp))
        restored = Ink(arm)
        restored.load_state_dict(load_file(str(temp)), strict=True)
        assert all(torch.equal(restored.state_dict()[k], v) for k, v in state.items())
        assert (data, bind) == fixed(pin)
        timing = bound(start)
        assert timing["wall_seconds"] <= 10800
        document = dict(
            arm=arm,
            bindings=bind,
            weights=sha(temp),
            bytes=temp.stat().st_size,
            initial=initial,
            seed=SEED,
            parameters=net.sizes(),
            order=data["files"]["order.npy"],
            exposures=data["exposures"],
            draws=reader.draws.hexdigest(),
            deformations=checks,
            steps=STEP,
            batch=plan.BATCH,
            framework=str(torch.__version__),
            device=dev.usage(),
            sessions=sessions,
            history=history,
            pass_seconds=duration,
            cost=timing,
        )
        temp.rename(path)
        write(out, document)
        print("terminal", sha(out), arm, sha(path), timing, flush=True)


if __name__ == "__main__":
    learn(*sys.argv[1:])
