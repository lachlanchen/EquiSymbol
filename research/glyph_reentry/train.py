"""Resident photography training. Trial states are always discarded."""

from dataclasses import dataclass, asdict
from hashlib import sha256
import math
import sys
import numpy as np
from safetensors.torch import save, load_file
import torch
from equisymbol.visual_dialogue import word_vision as net
from research.reading_field import study as gpu
from . import study as s, dataset, objective
from .study import c


@dataclass(frozen=True)
class Plan:
    epochs: int
    batch: int
    peak: float
    roll: float
    statistics: tuple


CONFIG = {
    "detector": Plan(
        24, 16, 0.0018, 0.995, ("center_nats", "overlap", "over_half", "probability")
    ),
    "matcher": Plan(
        24, 448, 0.00125, 0.995, ("pair_nats", "page_hit", "slot_nats", "slot_hit")
    ),
}


def rate(plan, j, n):
    if not 1 <= j <= n:
        raise ValueError("Schedule")
    part = j / n
    if part <= 0.055:
        return plan.peak * (0.02 + 0.98 * part / 0.055)
    return plan.peak * (
        0.025 + 0.975 * 0.5 * (1.0 + math.cos(math.pi * (part - 0.055) / 0.945))
    )


def choose(count, plan):
    rng = np.random.default_rng(s.SEED)
    m = -(-count // plan.batch)
    orders = []
    for k in range(plan.epochs):
        a = rng.permutation(count)
        need = plan.batch * m - count
        orders.append(
            np.concatenate((a, rng.choice(count, need, replace=False))) if need else a
        )
    return np.concatenate(orders).reshape(-1, plan.batch)


def fingerprint(state):
    h = sha256()
    for k, t in sorted(state.items()):
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def shadow(module, roll):
    d = module.state_dict()
    live = [v for v in d.values() if v.is_floating_point()]
    smoothed = [v.clone() for v in live]

    @torch.no_grad()
    def update():
        torch._foreach_lerp_(smoothed, live, 1.0 - roll)

    def retrieve():
        it = iter(smoothed)
        return {
            k: (next(it) if v.is_floating_point() else v).cpu().contiguous()
            for k, v in d.items()
        }

    return update, retrieve


def fit(tag, source_pin, device, probe):
    torch.manual_seed(s.SEED)
    plan = CONFIG[tag]
    items, inputs = dataset.read(tag, source_pin, device)
    rows = len(items[0])
    batches = choose(rows, plan)
    initial = net.build(tag)
    st = fingerprint(initial.state_dict())
    model = initial.to(device=device, memory_format=torch.channels_last)
    params = sum(v.numel() for v in model.parameters())
    routine = objective.detect if tag == "detector" else objective.match
    opt_args = dict(weight_decay=0.02, betas=(0.9, 0.98), eps=1e-8)
    n = len(batches)
    count = 16 if probe else n
    choices = torch.as_tensor(batches[:count], device=device)
    lrs = torch.tensor([rate(plan, j + 1, n) for j in range(count)], device=device)
    lr = torch.zeros((), device=device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, fused=True, capturable=True, **opt_args
    )
    update, retrieve = shadow(model, plan.roll)
    ids = torch.empty_like(choices[0])
    fields = ("objective", "norm", *plan.statistics)
    measures = torch.zeros(len(fields), device=device)
    calls = torch.zeros((), dtype=torch.long, device=device)
    print(tag, params, n, inputs, flush=True)

    def iteration():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, parts = routine(model, items, ids)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True)
        opt.step()
        update()
        calls.add_(1)
        measures.add_(
            torch.cat((loss.detach()[None], norm.detach()[None], parts.detach()))
        )

    history = []
    low = 0
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    start = gpu.NOW()
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        for j in range(count):
            ids.copy_(choices[j])
            lr.copy_(lrs[j])
            if j < 4:
                iteration()
            else:
                if j == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        iteration()
                graph.replay()
            if j in (0, 3, 4) or (j + 1) % 256 == 0 or j + 1 == count:
                values = (measures / (j + 1 - low)).tolist()
                if (
                    int(calls) != j + 1
                    or not all(map(math.isfinite, values))
                    or abs(float(lr) - rate(plan, j + 1, n)) > 1e-9
                ):
                    raise ArithmeticError((j, values))
                history.append(
                    dict(
                        first=low + 1,
                        last=j + 1,
                        lr=float(lr),
                        elapsed_s=gpu.NOW() - start,
                        means=dict(zip(fields, values, strict=True)),
                    )
                )
                print(
                    tag,
                    j + 1,
                    *[round(v, 5) for v in values],
                    round(history[-1]["elapsed_s"], 2),
                    flush=True,
                )
                measures.zero_()
                low = j + 1
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    seconds = gpu.NOW() - start
    if len(opt.state) != len(list(model.parameters())) or {
        int(a["step"]) for a in opt.state.values()
    } != {count}:
        raise ArithmeticError("Wrong optimizer count")
    state = retrieve()
    final = fingerprint(state)
    if st == final or not all(torch.isfinite(v).all().item() for v in state.values()):
        raise ArithmeticError("Invalid terminal parameters")
    net.build(tag).load_state_dict(state, strict=True)
    info = dict(
        initial=st,
        final=final,
        history=history,
        seconds=seconds,
        train_step=count,
        all_steps=n,
        parameters=params,
        order=c.digest(batches.astype("<i8").tobytes()),
        inputs=inputs,
        source_count=rows,
        images=count * plan.batch,
        plan=asdict(plan),
        optimizer=opt_args,
        ema=plan.roll,
        precision="BF16 autocast, FP32 master and accumulation",
    )
    return state, info


def code():
    return s.bind(
        s.R / "train.py",
        s.R / "dataset.py",
        s.R / "objective.py",
        s.M / "word_vision.py",
        "research/reading_field/study.py",
        "research/follow_ink/machine.py",
        "research/stream_runtime.py",
    )


def fitted(tag, pin):
    r, b = s.read(tag, pin)
    if (
        r["train_step"] != r["all_steps"]
        or r["images"] != r["all_steps"] * CONFIG[tag].batch
    ):
        raise ValueError("Nonterminal model")
    name = s.weight(tag)
    c.check(name, r["weights"])
    return r, b | {str(name): r["weights"]}


def main(tag, source, method, trial=None, detector=None):
    if (
        tag not in ("preflight", *s.PARTS)
        or bool(trial) != (tag != "preflight")
        or bool(detector) != (tag == "matcher")
    ):
        raise ValueError("Stage dependencies")
    t = s.begin(tag, gpu=True)
    r, b = s.read("source", source)
    assert r["roster"]["eligible"] and r["roster"]["overlap"] == 0
    b.update(code())
    b[str(s.A / "method.md")] = method
    c.verify(b)
    torch.set_num_threads(1)
    details = {}
    if tag == "preflight":
        with gpu.device(details) as device:
            results = {}
            for part in s.PARTS:
                state, info = fit(part, source, device, True)
                results[part] = info
                del state
                torch.cuda.empty_cache()
        s.publish(
            tag,
            t,
            b,
            source=source,
            method=method,
            discarded=True,
            gpu=details,
            probe=results,
        )
        return
    previous, p = s.read("preflight", trial)
    assert previous["bindings"] == b and previous["discarded"]
    b.update(p)
    if detector:
        a, links = fitted("detector", detector)
        assert a["trial"] == trial
        b.update(links)
    path = s.weight(tag)
    if path.exists():
        raise FileExistsError(path)
    with gpu.device(details) as device:
        state, info = fit(tag, source, device, False)
    check = previous["probe"][tag]
    for k in ["initial", "parameters", "order", "inputs", "source_count", "all_steps"]:
        if info[k] != check[k]:
            raise ValueError("Trial disagreement " + k)
    c.verify(b)
    sha = c.install(path, lambda fd: fd.write(save(state)))
    path.chmod(0o644)
    restored = load_file(str(path), device="cpu")
    assert fingerprint(restored) == info["final"]
    net.build(tag).load_state_dict(restored, strict=True)
    s.publish(
        tag,
        t,
        b,
        source=source,
        method=method,
        gpu=details,
        weights=sha,
        bytes=path.stat().st_size,
        trial=trial,
        previous=detector,
        seed=s.SEED,
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
