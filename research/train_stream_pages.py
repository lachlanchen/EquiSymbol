"""Learn to restore a missing glyph before attempting to give it a name.

One owner. All data, stochastic masks, checkpoint selection and the parameter
schedule are shared by the single-board and the distributed entry points.
"""

from __future__ import annotations
import sys
import math
import os
import hashlib
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import asdict
import numpy as np
import torch
from safetensors.torch import save_file

from research import measure_stream_pages as probe
from research import stream_page_schedule as order
from research import stream_visual_pretraining as core
from research import prepare_stream_pages as src
from radial.stream_selection_base import lexicon
from research.stream_runtime import job
from research.stream_legend import read, write, sha
from research.train_stream_corpus import energy

HERE = "research/train_stream_pages.py"
PLAN = src.PUBLIC / "method.md"
SCHEDULE = src.PUBLIC / "schedule.json"
FOLDER = src.PRIVATE / "pretrain"
FINAL = src.PUBLIC / "fit.json"
CURVE = src.PUBLIC / "curve.json"
TRACE = FOLDER / "cursor.json"
CURRENT = FOLDER / "latest.json"
REPORT = 64
CHECKPOINT = 2048
LR = 0.0008
WARM = 1536
ACCEPT = 1024
ASSESS = 16
BASE = order.BATCH


def pins():
    return {
        name: sha(name)
        for name in (
            HERE,
            "research/stream_page_schedule.py",
            "research/stream_legend.py",
            str(PLAN),
            "tests/test_stream_page_schedule.py",
            "tests/test_train_stream_pages.py",
        )
    } | probe.bind()


def frequency(preflight):
    if (
        preflight["warmup"] != 4
        or preflight["steps"] < 32
        or not preflight["updated"]
        or preflight["retained"]
        or preflight["code"] != probe.bind()
        or preflight["batch"] != BASE
    ):
        raise ValueError("Admission requires complete optimizer checks")
    times = [s["seconds"] for s in preflight["trace"][4:]]
    assert preflight["mean_seconds"] == sum(times) / len(times)
    assert np.median(times) == preflight["median_seconds"]
    return max(preflight["median_seconds"], preflight["mean_seconds"])


def fixed(info, path, devices):
    p = read(path)
    speed = frequency(p)
    assert p["devices"] == list(devices) and p["source"] == sha(src.SOURCE)
    iterations = order.steps(info["fit"]["pages"], speed)
    if iterations <= WARM or iterations % REPORT:
        raise ValueError("Budget too short")
    checks = sorted({0, 64, 256, 1024, *range(CHECKPOINT, iterations, CHECKPOINT), iterations})
    saves = sorted({min(ACCEPT, iterations), iterations, *(iterations * i // 4 for i in (1, 2, 3))})
    return dict(
        code=pins(),
        source=p["source"],
        basis=[str(path), sha(path)],
        rate_seconds=speed,
        micro=p["micro"],
        steps=iterations,
        predicted_hours=speed * iterations / 3600,
        checks=checks,
        saves=saves,
        physical=list(devices),
        parameters=p["sizes"],
        input_windows=BASE,
        loss=core.OBJECTIVE,
        parallel=len(devices),
        clip_norm=1.0,
        lr=LR,
        warmup=WARM,
        weight_decay=0.1,
    )


def rate(step, count):
    if step < 1 or step > count:
        raise ValueError("Unexpected update")
    if step < WARM:
        return LR * step / WARM
    u = (step - WARM) / (count - WARM)
    return LR * (0.54 + 0.46 * math.cos(math.pi * u))


def state_hash(model):
    h = hashlib.sha256()
    for name, v in model.state_dict().items():
        h.update(name.encode())
        h.update(memoryview(v.detach().cpu().contiguous().numpy()).cast("B"))
    return h.hexdigest()


def export(owner, model, step):
    key = state_hash(model)
    if len(set(owner.objects(key))) != 1:
        raise RuntimeError("Worker weights diverged")
    name = f"painter-{step:06}.safetensors"
    if owner.master:
        target = FOLDER / name
        tmp = target.with_suffix(".partial")
        save_file(model.state_dict(), str(tmp))
        fingerprint = sha(tmp)
        if target.exists() and sha(target) != fingerprint:
            raise RuntimeError("Preserve a different export from an interrupted update")
        os.replace(tmp, target)
    else:
        fingerprint = None
    value = owner.objects(fingerprint)[0]
    return dict(step=step, file=name, weights=value, tensors=key)


def directory(n):
    return FOLDER / f"recovery-{n:06}"


def save(model, optimizer, state):
    n = state["step"]
    dest = directory(n)
    if CURRENT.exists():
        old = read(CURRENT)
        if old["step"] >= n:
            raise ValueError("Refusing to overwrite a completed step")
        prior = directory(old["step"])
    else:
        prior = None
    with TemporaryDirectory(dir=FOLDER) as tmp:
        p = Path(tmp)
        raw = p / "recovery.pt"
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), state=state), raw)
        note = dict(step=n, checkpoint=sha(raw), schedule=state["schedule"])
        write(p / "index.json", note)
        if dest.exists():
            raise RuntimeError(f"Check interrupted directory {dest}")
        p.rename(dest)
    write(CURRENT, note)
    if prior is not None:
        if (
            prior.parent != FOLDER
            or not prior.is_dir()
            or prior.is_symlink()
            or read(prior / "index.json") != old
        ):
            raise ValueError("Unexpected recovery directory")
        for f in ("index.json", "recovery.pt"):
            (prior / f).unlink()
        prior.rmdir()


def restore(model, optimizer, pin, count):
    if not CURRENT.exists():
        return dict(step=0, schedule=pin, assessments=[], batches=[], checkpoints=[], sessions=[])
    data = read(CURRENT)
    n = data["step"]
    p = directory(n)
    raw = p / "recovery.pt"
    if (
        pin != data["schedule"]
        or (n % CHECKPOINT and n != count)
        or not 0 < n <= count
        or data != read(p / "index.json")
        or sha(raw) != data["checkpoint"]
    ):
        raise ValueError("Invalid resumption")
    obj = torch.load(raw, map_location="cpu", weights_only=True)
    state = obj["state"]
    assert state["step"] == n and state["schedule"] == pin
    for x in state["checkpoints"]:
        assert sha(FOLDER / x["file"]) == x["weights"]
    model.load_state_dict(obj["model"])
    optimizer.load_state_dict(obj["optimizer"])
    return state


def bench_keys(dev, keys, owner):
    data = []
    for i, rows in enumerate(keys):
        for j in range(0, len(rows), ASSESS):
            if (i + (j // ASSESS)) % owner.world != owner.rank:
                continue
            # Fixed independent masks, identical at every measured checkpoint.
            data.append((i, dev.pull(rows[j : j + ASSESS]), 10**7 + i * 101 + j // ASSESS))
    return data


@torch.inference_mode()
def assess(model, owner, views, data, step):
    model.eval()
    stats = torch.zeros((len(src.GROUPS), len(core.LABELS)), dtype=torch.float64, device=owner.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, actual, seed in data:
            task = core.fetch(views, actual, seed)
            _, r = core.losses(model, task)
            stats[i].add_(r)
    record = owner.sum(stats).cpu()
    model.train()
    if not torch.isfinite(record).all():
        raise RuntimeError("Non-finite evaluation")
    return dict(
        step=step,
        groups={k: core.report(r) for k, r in zip(src.GROUPS, record, strict=True)},
        overall=core.report(record.sum(0)),
    )


def begin_run(owner, pin, preflight, method):
    if not __debug__ or sha(PLAN) != method or FINAL.exists():
        raise ValueError("Need a signed, uncompleted training plan")
    info, _ = probe.sealed(owner, pin)
    path = src.PUBLIC / f"preflight-{owner.world}-{preflight}.json"
    meta = fixed(info, path, owner.gpus)
    keys, draw = order.shuffled(info, meta["steps"])
    val, subset = order.validation(info)
    meta.update(draw=draw, dev=subset)
    if owner.master:
        FOLDER.mkdir(parents=True, exist_ok=True)
        if not SCHEDULE.exists():
            write(SCHEDULE, meta)
    owner.barrier()
    if meta != read(SCHEDULE):
        raise ValueError("Mismatched training plan")
    return info, keys, val, meta, sha(SCHEDULE)


def scalar(t):
    return round(t, 5)


def summarize(owner, totals, state, seconds, lr, step):
    block = owner.sum(totals).cpu()
    observations = core.report(block[1:-1])
    if not torch.isfinite(block).all():
        raise RuntimeError("Non-finite optimizer values")
    value = float(block[0]) / (REPORT * owner.world)
    norm = float(block[-1]) / (REPORT * owner.world)
    reading = dict(step=step, lr=lr, loss=value, norm=norm, seconds=seconds, train=observations)
    state["batches"].append(reading)
    if owner.master:
        print(
            "step",
            step,
            "loss",
            scalar(value),
            "norm",
            scalar(norm),
            "bits",
            scalar(observations["bits_mean"]),
            "fraction",
            scalar(observations["exact_mean"]),
            "visible",
            scalar(observations["visible_exact_mean"]),
            "clock",
            round(seconds, 2),
            flush=True,
        )
    return reading


def validate(owner, state, x):
    state["assessments"].append(x)
    if owner.master:
        r = x["overall"]
        print(
            "dev",
            x["step"],
            *(
                scalar(r[k])
                for k in (
                    "bits_mean",
                    "exact_mean",
                    "square_mean",
                    "visible_exact_mean",
                    "ground_accuracy",
                )
            ),
            flush=True,
        )


def train(owner, pin, preflight, method):
    base = time.perf_counter()
    entry = energy(owner.gpus)
    info, order_ids, val, meta, sealed = begin_run(owner, pin, preflight, method)
    count = meta["steps"]
    size = meta["micro"]
    micro = BASE // size
    assert micro % owner.world == 0
    codec = lexicon()[0]
    pages = core.Pages(codec, "fit")
    dev = core.Pages(codec, "dev")
    assert pages.source.binary == dev.source.binary == info["fit"]["binary"]
    evaluation = bench_keys(dev, val, owner)
    views = core.Images.load(owner.device)
    model, net, opt = probe.setup(owner)
    assert model.sizes() == meta["parameters"]
    state = restore(model, opt, sealed, count)
    start = state["step"]
    if len(set(owner.objects((start, state_hash(model))))) != 1:
        raise RuntimeError("Unsynchronized start")
    run = dict(start=start, invocation=os.environ.get("INVOCATION_ID"), begin=entry)
    state["sessions"].append(run)
    if owner.master:
        print("Training", start, count, sealed, "hours", round(meta["predicted_hours"], 3), flush=True)
    if not start:
        validate(owner, state, assess(model, owner, views, evaluation, 0))

    batches = order_ids.reshape(count, micro, size)
    clock = time.perf_counter()
    total = None
    for step in range(start + 1, count + 1):
        lr = rate(step, count)
        batch = order.unpack(batches[step - 1])

        def make(ix):
            return core.fetch(views, pages.pull(batch[ix]), (step - 1) * micro + ix)

        scalars = core.update(net, opt, owner, micro, lr, make)
        if total is None:
            total = scalars
        else:
            total.add_(scalars)
        if step % REPORT:
            continue
        torch.cuda.synchronize()
        train_cost = time.perf_counter() - clock
        reading = summarize(owner, total, state, train_cost, lr, step)
        total = None
        state["step"] = step
        if step in meta["checks"]:
            validate(owner, state, assess(model, owner, views, evaluation, step))
        if step in meta["saves"]:
            state["checkpoints"].append(export(owner, model, step))
        if not step % CHECKPOINT or step == count:
            run.update(step=step, end=energy(owner.gpus), costs=probe.cost(owner, base))
            if owner.master:
                save(model, opt, state)
                print("checkpoint", step, read(CURRENT)["checkpoint"], flush=True)
            owner.barrier()
        if owner.master:
            write(
                TRACE,
                dict(
                    schedule=sealed,
                    total=count,
                    wall=time.perf_counter() - base,
                    last=reading,
                    dev=state["assessments"][-1]["overall"],
                    measured=state["assessments"][-1]["step"],
                    recovery=read(CURRENT) if CURRENT.exists() else None,
                ),
            )
        clock = time.perf_counter()

    assert state["step"] == count
    assert [x["step"] for x in state["assessments"]] == meta["checks"]
    assert [x["step"] for x in state["checkpoints"]] == meta["saves"]
    assert len(state["batches"]) == count // REPORT
    recorded = state["checkpoints"][-1]
    if state_hash(model) != recorded["tensors"]:
        raise RuntimeError("Final tensors differ from export")
    run.update(step=count, end=energy(owner.gpus), costs=probe.cost(owner, base))
    if owner.master:
        assert pins() == meta["code"] and sha(SCHEDULE) == sealed
        for x in state["checkpoints"]:
            assert sha(FOLDER / x["file"]) == x["weights"]
        write(CURVE, state)
        totals = {k: sum(b["train"][k] for b in state["batches"]) for k in core.LABELS}
        write(
            FINAL,
            dict(
                source=pin,
                schedule=sealed,
                curve=sha(CURVE),
                recovery=read(CURRENT),
                steps=count,
                seed=core.SEED,
                configuration=asdict(model.context.cfg),
                sizes=model.sizes(),
                camera=src.CAMERA_SHA,
                selected=recorded,
                initial=state["assessments"][0],
                final=state["assessments"][-1],
                counts=totals,
                elapsed_train=sum(b["seconds"] for b in state["batches"]),
                runs=state["sessions"],
                torch=str(torch.__version__),
            ),
        )
        print("complete", count, sha(FINAL), recorded, flush=True)


def main(pin, micro, method):
    with job(0.61) as owner:
        train(owner, pin, int(micro), method)


if __name__ == "__main__":
    main(*sys.argv[1:])
