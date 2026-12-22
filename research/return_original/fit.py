"""A single shared visual fit. The learning rate, sampling and exit point are fixed."""

from dataclasses import asdict
import math
import sys
from time import perf_counter
import numpy as np
from safetensors.torch import save
import torch
from equisymbol.visual_dialogue import return_original as m
from research.reading_field import study as gpu
from research.glyph_reentry import study as eye, train as old
from . import study as s, material
from .study import c

EPOCHS = 24
RATE = (0.00018,)
OPT = dict(weight_decay=0.02, betas=(0.9, 0.98), eps=1e-8)
STATS = (
    "loss",
    "gradient",
    "positive_dot",
    "negative_dot",
    "hit",
    "contrastive",
    "verification",
)


def origin():
    data, _ = eye.read("matcher", s.prior.MATCHER)
    if data["train_step"] != data["all_steps"] or not data["trial"]:
        raise ValueError("Partial matcher")
    assert c.check(eye.weight("matcher"), data["weights"])
    return data["weights"]


def order(n, batch):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    result = []
    for _ in range(EPOCHS):
        perm = rng.permutation(n)
        tail = (-n) % batch
        if tail:
            perm = np.concatenate((perm, rng.choice(n, tail, replace=False)))
        view = rng.integers(0, 4, len(perm))
        result.append(np.stack((perm, view), axis=1).reshape(-1, batch, 2))
    return np.concatenate(result).astype("<i8")


def objective(queries, photos, labels):
    if queries.dtype != torch.float32 or photos.dtype != torch.float32:
        raise TypeError("Expect float32 normalized vectors")
    sim = queries @ photos.T
    same = labels[:, None].eq(labels[None, :])
    positive = same.float()
    negative = 1.0 - positive
    logits = 16 * (sim - 0.5)
    per = positive / positive.sum(1, keepdim=True)
    contrastive = (
        -0.5 * (per * (logits.log_softmax(1) + logits.log_softmax(0))).sum(1).mean()
    )
    n = positive.sum()
    d = negative.sum()
    verification = 0.5 * (
        (torch.nn.functional.softplus(-logits) * positive).sum() / n
        + (torch.nn.functional.softplus(logits) * negative).sum() / d
    )
    # A group-free batch cannot have a balanced logistic loss. The caller rejects
    # nonfinite outcomes at the first recorded step and before publication.
    with torch.no_grad():
        stats = torch.stack(
            (
                (sim * positive).sum() / n,
                (sim * negative).sum() / d,
                labels[logits.argmax(1)].eq(labels).float().mean(),
                contrastive.detach(),
                verification.detach(),
            )
        )
    return contrastive + 0.5 * verification, stats


def run(n, batch, device, trial):
    torch.manual_seed(s.SEED)
    printed = material.tensors(device)
    torch.set_float32_matmul_precision("highest")
    material_size = sum(v.element_size() * v.numel() for v in printed.values())
    schedule = order(n, batch)
    net = m.load(sha=origin(), path=eye.weight("matcher"), parent=True).requires_grad_(
        True
    )
    init = old.fingerprint(net.state_dict())
    net = net.to(device=device, memory_format=torch.channels_last).train()
    sizes = {"visual": sum(p.numel() for p in net.parameters())}
    update, retrieve = old.shadow(net, 0.995)
    count = 16 if trial else len(schedule)
    ids = torch.as_tensor(schedule[:count], device=device)
    plans = [old.Plan(EPOCHS, batch, r, 0.995, STATS) for r in RATE]
    rates = [
        torch.tensor(
            [old.rate(plan, j + 1, len(schedule)) for j in range(count)], device=device
        )
        for plan in plans
    ]
    opt = torch.optim.AdamW(
        [
            dict(params=group, lr=lr[0])
            for group, lr in zip([net.parameters()], rates, strict=True)
        ],
        fused=True,
        capturable=True,
        **OPT,
    )
    print("paired", count, batch, sizes, material_size, flush=True)
    t = perf_counter()
    records = []
    total = torch.zeros(len(STATS), device=device, dtype=torch.float64)
    begin = 0
    for j in range(count):
        opt.zero_grad(set_to_none=True)
        for stage, lr in zip(opt.param_groups, rates, strict=True):
            stage["lr"] = lr[j]
        slot, which = ids[j].unbind(-1)
        label = printed["groups"][slot]
        x = torch.cat([printed["strips"][slot], printed["photos"][slot, which]])[
            :, None
        ]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            q, p = net(x.contiguous(memory_format=torch.channels_last)).chunk(2)
        loss, stats = objective(q, p, label)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, foreach=True)
        opt.step()
        update()
        with torch.no_grad():
            total.add_(torch.cat((loss[None], gradient[None], stats)).double())
        if j in (0, 3) or (j + 1) % 256 == 0 or j + 1 == count:
            vals = (total / (j + 1 - begin)).tolist()
            if not all(map(math.isfinite, vals)):
                raise ArithmeticError((j, vals))
            rates_now = [float(g["lr"]) for g in opt.param_groups]
            for plan, value in zip(plans, rates_now, strict=True):
                assert abs(value - old.rate(plan, j + 1, len(schedule))) < 1e-9
            records.append(
                dict(
                    first=begin + 1,
                    last=j + 1,
                    seconds=perf_counter() - t,
                    rates=rates_now,
                    means=dict(zip(STATS, vals, strict=True)),
                )
            )
            print(
                "fit",
                j + 1,
                round(vals[0], 4),
                *[round(v, 3) for v in vals[-4:]],
                round(records[-1]["seconds"], 2),
                flush=True,
            )
            begin = j + 1
            total.zero_()
    torch.cuda.synchronize(device)
    seconds = perf_counter() - t
    assert len(opt.state) == len(list(net.parameters())) and {
        int(a["step"]) for a in opt.state.values()
    } == {count}
    weights = retrieve()
    final = old.fingerprint(weights)
    if init == final or not all(
        torch.isfinite(x).all().item() for x in weights.values()
    ):
        raise ArithmeticError("Corrupt averages")
    check = m.matcher()
    check.load_state_dict(weights, strict=True)
    raw = save(weights)
    return raw, dict(
        batch=batch,
        total_steps=len(schedule),
        steps=count,
        seconds=seconds,
        images=batch * count,
        initializer=init,
        final=final,
        training_bytes=material_size,
        examples=n,
        parameters=sum(sizes.values()),
        parts=sizes,
        order=c.digest(schedule.tobytes()),
        settings=[asdict(p) for p in plans],
        optimizer=OPT,
        progress=records,
        bytes=len(raw),
        precision="AMP bfloat16, float32 master weights and losses",
        seed=s.SEED,
    )


def check_trial(b, doc, batch):
    if (
        doc["bindings"] != b
        or not doc["discarded"]
        or doc["steps"] != 16
        or doc["batch"] != batch
    ):
        raise ValueError(
            "Require a separate 16-step discarded trial on the identical sources"
        )


def check_fit(doc):
    if (
        doc["discarded"]
        or not doc["trial"]
        or doc["steps"] != doc["total_steps"]
        or doc["steps"] != EPOCHS * math.ceil(doc["examples"] / doc["batch"])
        or doc["images"] != doc["batch"] * doc["steps"]
        or doc["initializer"] == doc["final"]
    ):
        raise ValueError("Partial training")


def loaded(pin):
    doc, b = s.read("fit", pin)
    check_fit(doc)
    path = c.check(m.WEIGHTS, doc["weights"])
    if path.stat().st_size != doc["bytes"]:
        raise ValueError("Weight archive")
    return doc, b | {str(path): doc["weights"]}


def main(stage, projection, trial=None, *, batch=256):
    if (
        stage not in {"trial", "fit"}
        or (stage == "trial") == bool(trial)
        or batch != 256
    ):
        raise ValueError("Expected separate trial and fit")
    if m.WEIGHTS.exists():
        raise FileExistsError(m.WEIGHTS)
    t = s.begin(stage)
    data, b = material.inspect(projection)
    assert data["test_references"] is False
    n = data["n"]
    b = (
        b
        | s.bind(s.R / "fit.py")
        | old.code()
        | {
            str(eye.path("matcher")): s.prior.MATCHER,
            str(eye.weight("matcher")): origin(),
        }
    )
    if trial:
        probe, extra = s.read("trial", trial)
        check_trial(b, probe, batch)
        b.update(extra)
    c.verify(b)
    details = {}
    with gpu.device(details) as device:
        raw, info = run(n, batch, device, not trial)
    info.update(
        discarded=not trial,
        trial=trial,
        gpu=details,
        matcher=s.prior.MATCHER,
        material=projection,
        test_references=False,
    )
    if trial:
        for key in (
            "initializer",
            "order",
            "parts",
            "parameters",
            "batch",
            "total_steps",
            "examples",
            "seed",
        ):
            if probe[key] != info[key]:
                raise ValueError("Trial discrepancy " + key)
        check_fit(info)
        c.verify(b)
        sha = c.install(m.WEIGHTS, lambda stream: stream.write(raw))
        m.WEIGHTS.chmod(0o644)
        test = m.load(sha=sha)
        if old.fingerprint(test.state_dict()) != info["final"]:
            raise ValueError("Terminal checkpoint")
        info["weights"] = sha
    else:
        info["discarded_state_sha256"] = c.digest(raw)
    s.publish(stage, t, b, **info)


if __name__ == "__main__":
    main(*sys.argv[1:])
