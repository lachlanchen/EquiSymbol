"""Matched visual readers. One initialisation, training roster and terminal epoch."""

from __future__ import annotations
from hashlib import sha256
import math
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file, save

from research.glyph_reentry.train import fingerprint
from research.reading_field import study as gpu
from equisymbol.visual_dialogue import word_binding as net

from . import observe, study as s
from .study import c

PASSES = 16
BATCH = 64


def schedule(n):
    if n < 2:
        raise ValueError("Need contrastive examples")
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    batches = []
    for i in range(PASSES):
        x = rng.permutation(n)
        part = [x[j : j + BATCH] for j in range(0, n, BATCH)]
        if len(part[-1]) == 1:
            part[-2:] = [np.concatenate(part[-2:])]
        batches.append(part)
    return batches


def digest(steps):
    h = sha256()
    for epoch in steps:
        for x in epoch:
            h.update(len(x).to_bytes(4, "little"))
            h.update(x.astype("<i8").tobytes())
    return h.hexdigest()


def rate(j, total):
    k = j / total
    if not 0 < k <= 1:
        raise ValueError("Invalid schedule")
    if k <= 0.05:
        return 0.0008 * k / 0.05
    return 0.0008 * (0.05 + 0.475 * (1.0 + math.cos(math.pi * (k - 0.05) / 0.95)))


def sample(data, index):
    subject = data["slot"][index]
    return (
        data["scene"].index_select(0, subject).float(),
        data["question"].index_select(0, index).float(),
        *(
            data[k].index_select(0, index)
            for k in ("count", "length", "index", "best", "visible")
        ),
        data["target"].index_select(0, index).float(),
    )


def train(mode, steps, data, device):
    torch.manual_seed(s.SEED)
    model = net.Learner()
    initial = fingerprint(model.state_dict())
    model = model.train().to(device)
    groups = [
        dict(
            params=[p for p in model.parameters() if (p.dim() >= 2) == matrix],
            weight_decay=0.03 if matrix else 0.0,
        )
        for matrix in (True, False)
    ]
    optimizer = torch.optim.AdamW(
        groups, lr=0.0008, betas=(0.9, 0.98), fused=device.type == "cuda"
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    then = perf_counter()
    n = sum(map(len, steps))
    history = []
    j = 0
    for e, batches in enumerate(steps):
        t = torch.zeros(5, device=device)
        members = 0
        for ids in batches:
            j += 1
            for group in optimizer.param_groups:
                group["lr"] = rate(j, n)
            index = torch.as_tensor(ids, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss, stats = model(*sample(data, index), mode)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            v = torch.cat((stats, norm.detach().reshape(1)))
            t += v * len(ids)
            members += len(ids)
            if j % 32 == 0 and not torch.isfinite(t).all().item():
                raise FloatingPointError("Nonfinite step")
            optimizer.step()
        assert members == len(data["slot"])
        report = (t / members).tolist()
        if not np.isfinite(report).all():
            raise FloatingPointError("Nonfinite epoch")
        seconds = perf_counter() - then
        history.append(
            dict(
                epoch=e + 1,
                examples=members,
                step=j,
                seconds=seconds,
                **dict(
                    zip(
                        (
                            "total",
                            "location",
                            "prediction",
                            "index_accuracy",
                            "gradient_norm",
                        ),
                        report,
                    )
                ),
            )
        )
        print(
            mode,
            e + 1,
            j,
            *(round(v, 5) for v in report),
            round(seconds, 2),
            flush=True,
        )
    assert j == n
    state = {
        k: t.cpu().contiguous() for k, t in model.choice.eval().state_dict().items()
    }
    if not all(x.isfinite().all().item() for x in model.state_dict().values()):
        raise FloatingPointError("Nonfinite model")
    meta = dict(
        initial=initial,
        terminal=fingerprint(state),
        history=history,
        seconds=seconds,
        choice_parameters=sum(p.numel() for p in model.choice.parameters()),
        predictor_parameters=sum(p.numel() for p in model.predict.parameters()),
    )
    return state, meta


def read(pin, device):
    item, b = s.read("fit", pin)
    if set(item["readers"]) != set(s.CONDITIONS):
        raise ValueError("Incomplete release")
    models = {}
    for mode in s.CONDITIONS:
        r = item["readers"][mode]
        path = c.check(s.weight(mode), r["sha"])
        state = load_file(str(path), device="cpu")
        if r["terminal"] != fingerprint(state) or len(r["history"]) != PASSES:
            raise ValueError("Wrong reader")
        module = net.Choice()
        module.load_state_dict(state, strict=True)
        models[mode] = module.eval().requires_grad_(False).to(device)
        b[str(path)] = r["sha"]
    return models, item, b


def main(observed):
    t = s.begin("fit", True)
    if any(s.weight(k).exists() for k in s.CONDITIONS):
        raise FileExistsError("Prior weights")
    b = s.bind(s.R / "fit.py")
    results = {}
    cost = {}
    with gpu.device(cost) as device:
        device = torch.device(device)
        data, r, inputs = observe.read(observed, device)
        b = b | inputs
        roster = r["roster"]
        n = roster["questions"]
        assert n >= 9000 and len(data["slot"]) == n
        steps = schedule(n)
        torch.set_float32_matmul_precision("high")
        for mode in s.CONDITIONS:
            state, info = train(mode, steps, data, device)
            results[mode] = (state, info)
            torch.cuda.empty_cache()
    assert len({r["initial"] for _, r in results.values()}) == 1
    c.verify(b)
    saved = {}
    for mode, (state, info) in results.items():
        path = s.weight(mode)
        key = c.install(path, lambda fd: fd.write(save(state)))
        path.chmod(0o644)
        check = load_file(str(path), device="cpu")
        assert info["terminal"] == fingerprint(check)
        net.Choice().load_state_dict(check, strict=True)
        saved[mode] = dict(info, sha=key, bytes=path.stat().st_size)
    s.publish(
        "fit",
        t,
        b,
        gpu=cost,
        observed=observed,
        source=r["source"],
        detector=r["detector"],
        matcher=r["matcher"],
        roster=roster,
        order=digest(steps),
        batch=BATCH,
        passes=PASSES,
        seed=s.SEED,
        readers=saved,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
