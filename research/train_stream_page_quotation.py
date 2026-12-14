"""Matched transfer from masked image restoration into answer localization."""

from __future__ import annotations
from math import cos, pi
from time import perf_counter
from pathlib import Path
import os
import sys

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from radial.stream_visual_encoder import Context
from radial.stream_visual_quotation import Quoter, ARMS, CAMERA_SHA, restore
from radial.stream_image_pointer import marginal
from research import stream_page_quotation as data
from research import replay_stream_page_ink as audit
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy

PUBLIC, HERE = data.PUBLIC, data.HERE
SCRIPT = "research/train_stream_page_quotation.py"
REGISTRY = "c10c8fdd730f0262a3a13292f19edd450891bf3061abaf3f9a2091d5671e21c5"
ADMISSION = PUBLIC / "admission.json"
BODY_SEED = 8122685
HEAD_SEED = 8122720
SEED = 8122721
WARMUP = round(0.05 * 13575)
PEAK = 0.0005
SLOW = 0.00010
PERIOD = 128
N = 13575
TRAINING = (
    "radial/stream_visual_quotation.py",
    "radial/stream_visual_encoder.py",
    "research/stream_runtime.py",
    "research/stream_foreign_features.py",
    "research/train_stream_corpus.py",
    "research/replay_stream_page_ink.py",
    "tests/test_stream_page_quotation.py",
    "tests/test_train_stream_page_quotation.py",
    SCRIPT,
)


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Unknown experiment")
    return PUBLIC / f"fit-{arm}.json", HERE / (arm + ".safetensors")


def bindings(replay):
    if not __debug__ or not replay or sha(audit.RECEIPT) != replay:
        raise ValueError("Require signed image replay")
    report = read(audit.RECEIPT)
    if not (report["conditions"]["eligible"] and all(report["conditions"]["conditions"].values())):
        raise ValueError("Image qualification failed")
    assert report["method"] == audit.PLAN_SHA == sha(audit.PLAN) and report["schedule"] == audit.BIND
    assert all(sha(k) == v for k, v in report["code"].items())
    assert sha(audit.train.FINAL) == report["fit"]
    model = read(audit.train.FINAL)
    assert model["schedule"] == sha(audit.train.SCHEDULE) == audit.BIND and model["camera"] == CAMERA_SHA
    assert model["selected"]["weights"] == report["weights"]
    assert model["steps"] == model["selected"]["step"] == 174592
    assert sha(audit.train.FOLDER / model["selected"]["file"]) == report["weights"]
    assert sha(data.DOC) == REGISTRY and sha(data.METHOD) == data.RULE
    return dict(
        pretraining=report["fit"],
        images=replay,
        initial_weights=report["weights"],
        material=REGISTRY,
        protocol=data.RULE,
        source={p: sha(p) for p in TRAINING},
    )


def rates(i, total=N):
    if not 1 <= i <= total or total <= WARMUP:
        raise ValueError("Unexpected update")
    if i <= WARMUP:
        return i / WARMUP
    v = (i - WARMUP) / (total - WARMUP)
    return 0.55 + 0.45 * cos(pi * v)


def new(arm, weights=None):
    torch.manual_seed(BODY_SEED)
    backbone = Context()
    if arm == "pages":
        if weights is None:
            raise ValueError("Missing terminal encoder")
        if isinstance(weights, (str, Path)):
            weights = load_file(str(weights))
        backbone.load_state_dict(
            {name[8:]: x for name, x in weights.items() if name.startswith("context.")}, strict=True
        )
    elif weights is not None:
        raise ValueError("Random controls cannot load any weights")
    torch.manual_seed(HEAD_SEED)
    model = Quoter(arm, backbone)
    state = data.prior.tensors(model)
    evidence = {
        part: data.prior.digest({k: x for k, x in state.items() if k.startswith("encoder.") == old})
        for part, old in [("body", True), ("top", False)]
    }
    return model, evidence


def initialization(arm):
    fit = read(audit.train.FINAL)
    p = audit.train.FOLDER / fit["selected"]["file"]
    return new(arm, p if arm == "pages" else None)


def setup(net, device):
    torch.manual_seed(SEED)
    net.train().to(device)
    groups = []
    for main in (True, False):
        for matrix in (True, False):
            ps = [
                p
                for name, p in net.named_parameters()
                if (name.startswith("encoder.") == main and (p.ndim >= 2) == matrix)
            ]
            bound = SLOW if main and net.arm != "fast" else PEAK
            groups.append(dict(params=ps, peak=bound, lr=bound, weight_decay=0.1 if matrix else 0.0))
    assert sum(len(x["params"]) for x in groups) == len(list(net.parameters()))
    return torch.optim.AdamW(
        groups, lr=PEAK, betas=(0.9, 0.95), fused=torch.device(device).type == "cuda"
    )


def update(net, opt, batch, answers, bank, step):
    for g in opt.param_groups:
        g["lr"] = g["peak"] * rates(step)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bank.is_cuda):
        logits = net(batch, bank)
    loss = marginal(logits, answers)
    loss.mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
    torch._assert_async(torch.isfinite(norm) & torch.isfinite(loss).all(), "Optimizer failure")
    opt.step()
    with torch.no_grad():
        right = (logits.argmax(1, keepdim=True) == answers).any(1)
        return torch.stack((loss.sum(), right.sum(), norm)).detach().double()


def resource(start):
    cost = resources(start)
    if (
        cost["allocated"] >= 19 * 2**30
        or cost["swap"]
        or cost["cgroup_peak"] > 17 * 2**30
        or cost["wall_seconds"] > 9000
    ):
        raise RuntimeError("Resource bound exceeded")
    return cost


def preflight(cache, bindings, initial, device, begin):
    if ADMISSION.exists():
        raise ValueError("Existing timing evidence")
    # A full batch at the maximum bucket length reused only for measurement.
    w, x = max(cache.epochs[0], key=lambda u: (u[0], len(u[1])))
    assert w == 960 and len(x) == 32
    batches = [v for v in cache.epochs[0] if v[0] == w and len(v[1]) == 32][:24]
    assert len(batches) == 24
    progress = {}
    for arm in ARMS:
        model, identity = initialization(arm)
        progress[arm] = dict(initial=identity, dimensions=model.dimensions())
        if arm == "pages":
            testing, signature = model, identity
    assert len({r["initial"]["top"] for r in progress.values()}) == 1
    assert progress["random"] == progress["fast"] and progress["pages"] != progress["random"]
    assert testing.dimensions()["encoder"] == read(audit.train.FINAL)["sizes"]["context"]
    opt = setup(testing, device)
    times = []
    for i, (w, x) in enumerate(batches, 1):
        torch.cuda.synchronize()
        tick = perf_counter()
        batch, truth = cache.get(w, x)
        stats = update(testing, opt, batch, truth, cache.bank, i)
        torch.cuda.synchronize()
        times.append(perf_counter() - tick)
        assert stats.isfinite().all() and stats[2] > 0
    assert (
        data.prior.digest(
            {k: v for k, v in data.prior.tensors(testing).items() if not k.startswith("encoder.")}
        )
        != signature["top"]
    )
    touched = [
        name for name, p in testing.named_parameters() if p.grad is None or not p.grad.isfinite().all()
    ]
    assert not touched
    assert all(p.isfinite().all() for p in testing.parameters())
    v = dict(
        maximum_shape=[32, w],
        disposable_steps=24,
        retained=False,
        seconds=times,
        estimate_seconds=float(np.mean(times[4:]) * N),
        arms=progress,
        bindings=bindings,
        cost=resource(begin),
        begin=initial,
        end=energy((0,)),
    )
    write(ADMISSION, v)
    print("checked", v["estimate_seconds"], testing.dimensions(), v["cost"], sha(ADMISSION), flush=True)


def check_admission(bind, pin):
    if not pin or sha(ADMISSION) != pin:
        raise ValueError("Admission pin required")
    info = read(ADMISSION)
    if not (
        info["bindings"] == bind
        and info["disposable_steps"] == 24
        and not info["retained"]
        and info["cost"]["swap"] == 0
        and info["estimate_seconds"] < 8550
    ):
        raise ValueError("Training is outside the admitted envelope")
    return info


def checkpoint(arm, model, opt, history):
    name = HERE / (arm + "-latest.json")
    n = len(history["epochs"])
    folder = HERE / f"{arm}-{n}.pt"
    old = read(name) if name.exists() else None
    if old and old["epoch"] + 1 != n:
        raise RuntimeError("Unexpected previous recovery")
    path = folder.with_suffix(".tmp")
    state = dict(
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state(),
        history=history,
    )
    torch.save(state, path)
    if folder.exists():
        raise FileExistsError(folder)
    path.rename(folder)
    current = dict(epoch=n, sha256=sha(folder), arm=arm)
    write(name, current)
    if old:
        previous = HERE / f"{arm}-{n-1}.pt"
        if previous.is_symlink() or sha(previous) != old["sha256"] or old["arm"] != arm:
            raise RuntimeError("Unrecognized previous checkpoint")
        previous.unlink()
    return current


def train(arm, cache, bind, admission, initial, device, begin):
    fresh = check_admission(bind, admission)
    card, weights = paths(arm)
    if card.exists() or weights.exists():
        raise FileExistsError("Retain terminal outputs")
    model, identity = initialization(arm)
    dims = model.dimensions()
    assert fresh["arms"][arm] == dict(initial=identity, dimensions=dims)
    opt = setup(model, device)
    latest = HERE / (arm + "-latest.json")
    key = dict(arm=arm, initial=identity, bindings=bind, admission=admission, dimensions=dims)
    history = dict(epochs=[], passes=[], trace=[], contract=key)
    if latest.exists():
        saved = read(latest)
        epoch = saved["epoch"]
        assert saved["arm"] == arm and 1 <= epoch <= 5
        file = HERE / f"{arm}-{epoch}.pt"
        assert sha(file) == saved["sha256"]
        previous = torch.load(file, map_location="cpu", weights_only=True)
        history = previous["history"]
        assert len(history["epochs"]) == epoch and history["contract"] == key
        model.load_state_dict(previous["model"], strict=True)
        opt.load_state_dict(previous["optimizer"])
        torch.set_rng_state(previous["cpu"])
        torch.cuda.set_rng_state(previous["gpu"])
        del previous
    start = len(history["epochs"])
    step = sum(v["updates"] for v in history["epochs"])
    index = cache.meta["schedule"]
    assert step == start * index["per_epoch"]["updates"]
    run = dict(start=start, invocation=os.environ.get("INVOCATION_ID"), begin=initial)
    history["passes"].append(run)
    print(arm, "from", step, dims, identity, round(perf_counter() - begin, 3), flush=True)
    timer = perf_counter()
    for no, epoch_batches in enumerate(cache.epochs):
        if no < start:
            continue
        epoch = perf_counter()
        accum = torch.zeros(3, dtype=torch.float64, device=device)
        viewed = used = 0
        for j, (width, ix) in enumerate(epoch_batches, 1):
            page, answers = cache.get(width, ix)
            step += 1
            accum.add_(update(model, opt, page, answers, cache.bank, step))
            viewed += len(ix)
            used += len(ix) * width
            if j % PERIOD == 0 or j == len(epoch_batches):
                m, k, n = accum.tolist()
                assert np.isfinite([m, k, n]).all()
                stat = dict(
                    epoch=no + 1,
                    step=step,
                    updates=j,
                    seen=viewed,
                    padded=used,
                    nats=m / viewed,
                    correct=int(k),
                    norm=n / j,
                    encoder_lr=opt.param_groups[0]["lr"],
                    head_lr=opt.param_groups[-1]["lr"],
                    seconds=perf_counter() - epoch,
                )
                history["trace"].append(stat)
                print(
                    arm,
                    "step",
                    step,
                    "objective",
                    round(stat["nats"], 4),
                    "group",
                    int(k),
                    viewed,
                    "norm",
                    round(n / j, 3),
                    "time",
                    round(perf_counter() - timer, 2),
                    flush=True,
                )
        assert (
            len(epoch_batches) == index["per_epoch"]["updates"]
            and viewed == index["per_epoch"]["presentations"]
        )
        assert data.measurements.fingerprint(epoch_batches) == index["order"][no]
        history["epochs"].append(stat | dict(order=index["order"][no]))
        run.update(stop=no + 1, cost=resource(begin), end=energy((0,)))
        saved = checkpoint(arm, model, opt, history)
        print("recovery", arm, saved, flush=True)
    assert step == N and len(history["epochs"]) == 5
    assert all(p.isfinite().all() for p in model.parameters())
    assert all(int(s["step"]) == N for s in opt.state.values())
    tmp = weights.with_suffix(".tmp")
    save_file(data.prior.tensors(model), str(tmp))
    digest = data.prior.digest(data.prior.tensors(model))
    assert data.prior.digest(load_file(str(tmp))) == digest
    tmp.rename(weights)
    run.update(stop=5, cost=resource(begin), end=energy((0,)))
    result = dict(
        format="visual-quote/1",
        **key,
        camera=CAMERA_SHA,
        **index["total"],
        epochs=history["epochs"],
        trace=history["trace"],
        runs=history["passes"],
        recovery=saved,
        file=str(weights),
        weights=sha(weights),
        tensors=digest,
        cost=resource(begin),
    )
    write(card, result)
    check = restore(arm, sha(card))
    assert data.prior.digest(data.prior.tensors(check)) == digest
    print("terminal", arm, sha(card), result["weights"], result["cost"], flush=True)


def verify(pins):
    if len(pins) != len(ARMS):
        raise ValueError("Each control needs its own external receipt")
    results = {}
    for arm, pin in zip(ARMS, pins, strict=True):
        doc, weights = paths(arm)
        if not pin or sha(doc) != pin:
            raise ValueError("Check " + arm)
        item = read(doc)
        assert item["format"] == "visual-quote/1" and item["arm"] == arm and item["updates"] == N
        assert item["file"] == str(weights) and sha(weights) == item["weights"]
        assert item["cost"]["swap"] == 0 and len(item["epochs"]) == 5
        assert [e["order"] for e in item["epochs"]] == read(data.DOC)["schedule"]["order"]
        assert item["bindings"] == bindings(item["bindings"]["images"])
        assert (
            check_admission(item["bindings"], item["admission"])["arms"][arm]["initial"]
            == item["initial"]
        )
        results[arm] = item
    assert len({x["weights"] for x in results.values()}) == len(ARMS)
    assert len({x["admission"] for x in results.values()}) == 1
    return results


def main(arm, replay, admission=None):
    if arm not in ("check", *ARMS) or os.environ["CUDA_VISIBLE_DEVICES"] != "0":
        raise ValueError("Use one local computation")
    t = perf_counter()
    data.lens.numerical()
    with job(0.77) as owner:
        first = energy(owner.gpus)
        b = bindings(replay)
        HERE.mkdir(parents=True, exist_ok=True)
        cache = data.Cache(REGISTRY, owner.device)
        if arm == "check":
            preflight(cache, b, first, owner.device, t)
        else:
            train(arm, cache, b, admission, first, owner.device, t)


if __name__ == "__main__":
    main(*sys.argv[1:])
