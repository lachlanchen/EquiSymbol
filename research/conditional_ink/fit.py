"""A single shared visual fit. The learning rate, sampling and exit point are fixed."""

from dataclasses import asdict
import math
import sys
from time import perf_counter
import numpy as np
from safetensors.torch import load_file, save
import torch
from equisymbol.visual_dialogue import conditional_ink as m
from research.reading_field import study as gpu
from research.glyph_reentry import study as eye, train as old
from . import study as s, material, objective
from .study import c

EPOCHS = 24
RATE = (0.00024, 0.0012)
OPT = dict(weight_decay=0.02, betas=(0.9, 0.98), eps=1e-8)
STATS = (
    "loss",
    "gradient",
    "photo",
    "question",
    "answer",
    "box",
    "q_pair",
    "a_pair",
    "blank_hit",
    "ask_hit",
    "reply_hit",
    "both_hit",
)


def data_pin(detector, matcher):
    chosen = {"detector": detector, "matcher": matcher}
    if (detector, matcher) != (s.DETECTOR, s.MATCHER):
        raise ValueError("Missing original visual models")
    result = {}
    for k, pin in chosen.items():
        meta, _ = eye.read(k, pin)
        if meta["all_steps"] != meta["train_step"] or meta["trial"] is None:
            raise ValueError("Partial fit")
        path = eye.weight(k)
        c.check(path, meta["weights"])
        result[str(eye.path(k))] = pin
        result[str(path)] = meta["weights"]
    return result


def original():
    net = m.Model()
    net.detector.load_state_dict(load_file(str(eye.weight("detector")), device="cpu"))
    fields = load_file(str(eye.weight("matcher")), device="cpu")
    for k in ("study.weight", "study.bias", "frame"):
        del fields[k]
    net.strips.load_state_dict(fields)
    return net


def modules(net):
    vision, new = [], []
    for name, param in net.named_parameters():
        (vision if name.startswith(("strips.", "detector.")) else new).append(param)
    return vision, new


def order(count, batch):
    rng = np.random.default_rng(s.SEED)
    result = []
    for _ in range(EPOCHS):
        first = rng.permutation(count)
        pad = (-count) % batch
        if pad:
            first = np.concatenate((first, rng.choice(count, pad, replace=False)))
        result.append(first.reshape(-1, batch))
    return np.concatenate(result).astype("<i8")


def run(n, batch, device, trial):
    torch.manual_seed(s.SEED)
    printed = material.tensors(n, device)
    material_size = sum(v.element_size() * v.numel() for v in printed.values())
    schedule = order(n, batch)
    net = original()
    init = old.fingerprint(net.state_dict())
    net = net.to(device=device, memory_format=torch.channels_last).train()
    sizes = {
        k: sum(p.numel() for p in v)
        for k, v in zip(("prior", "added"), modules(net), strict=True)
    }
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
            for group, lr in zip(modules(net), rates, strict=True)
        ],
        fused=True,
        capturable=True,
        **OPT,
    )
    print("field", count, batch, sizes, material_size, flush=True)
    t = perf_counter()
    records = []
    total = torch.zeros(len(STATS), device=device, dtype=torch.float64)
    begin = 0
    for j in range(count):
        opt.zero_grad(set_to_none=True)
        for stage, lr in zip(opt.param_groups, rates, strict=True):
            stage["lr"] = lr[j]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, stats = objective.loss(net, printed, ids[j])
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
    check = m.Model()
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


def main(stage, projection, detector, matcher, trial=None, *, batch=24):
    if (
        stage not in {"trial", "fit"}
        or (stage == "trial") == bool(trial)
        or batch not in (16, 24)
    ):
        raise ValueError("Expected separate trial and fit")
    if m.WEIGHTS.exists():
        raise FileExistsError(m.WEIGHTS)
    t = s.begin(stage)
    data, b = material.inspect(projection)
    assert data["test_references"] is False
    n = data["counts"]["total"]
    b = (
        b
        | s.bind(s.R / "objective.py", s.R / "fit.py")
        | old.code()
        | data_pin(detector, matcher)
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
        detector=detector,
        matcher=matcher,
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
