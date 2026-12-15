"""One matched training run. No generation, validation or checkpoint selection."""

from __future__ import annotations

import os
import sys
from time import perf_counter
import torch
import numpy as np
from safetensors.torch import save_file, load_file

from research.glyph_law import inputs as src, engine as train
from research.stream_legend import read, write, sha
from research.stream_runtime import job, atomic_state
from research.train_stream_corpus import energy

TRIAL = "586e9e37e3840e86595adc833e61f68f3192ab0a3af03ec7acee5a16026c63e6"
EVAL = "81284704d4eca95679e4c8e2337c3af5ad155291940f719357a6424bcb5c80c2"
SAMPLE = 128
INTERVAL = 2048
SECONDS = 14400


def contract(arm):
    if not __debug__ or arm not in src.ARMS:
        raise ValueError("Specify a single registered arm")
    if sha(train.PROBE) != TRIAL or sha(src.PUBLIC / "evaluation.md") != EVAL:
        raise ValueError("Training source or outcome measure changed")
    trial = read(train.PROBE)
    assert trial["admitted"] and trial["reset"] and trial["source"] == train.SOURCE
    assert (
        trial["torch"] == str(torch.__version__) and sha("research/glyph_law/trial.py") == trial["code"]
    )
    assert trial["engine"] == train.pins()
    return dict(
        arm=arm,
        source=train.SOURCE,
        trial=TRIAL,
        evaluation=EVAL,
        fit_code=sha(__file__),
        hardware="single RTX 4090 D",
        torch=trial["torch"],
        initial=src.redraw.WEIGHTS,
        order=read(src.INPUTS)["plan"]["ordered"],
    )


def save(net, opt, root, auth, history):
    # The cursor always identifies a complete optimizer step in a signed file.
    # An interrupted save cannot invalidate the previous slot.
    current = root / "cursor.json"
    i = 1 - int(read(current)["slot"]) if current.exists() else 0
    dest = root / f"state{i}.pt"
    n = history["done"]
    atomic_state(
        dest,
        dict(
            auth=auth,
            history=history,
            net=net.state_dict(),
            opt=opt.state_dict(),
            cpu_rng=torch.get_rng_state(),
            device_rng=torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None,
        ),
    )
    pointer = dict(slot=i, arm=auth["arm"], done=n, state=sha(dest))
    write(current, pointer)
    return sha(current)


def restore(net, opt, root, auth, cursor):
    current = root / "cursor.json"
    if not cursor or sha(current) != cursor:
        raise ValueError("Explicit digest of latest verified recovery point required")
    pointer = read(current)
    assert pointer["slot"] in (0, 1) and pointer["arm"] == auth["arm"]
    file = root / f"state{pointer['slot']}.pt"
    if sha(file) != pointer["state"]:
        raise ValueError("Damaged optimizer state")
    data = torch.load(file, map_location="cpu", weights_only=True)
    log = data["history"]
    assert data["auth"] == auth and log["done"] == pointer["done"]
    assert log["curve"][-1]["step"] == log["done"]
    net.load_state_dict(data["net"], strict=True)
    opt.load_state_dict(data["opt"])
    torch.set_rng_state(data["cpu_rng"])
    if data["device_rng"] is not None:
        torch.cuda.set_rng_state(data["device_rng"])
    return log


def joules(start, end):
    if "boards" not in start or "boards" not in end:
        return None
    a, b = start["boards"][0], end["boards"][0]
    if a["uuid"] != b["uuid"] or b["millijoules"] < a["millijoules"]:
        return None
    return (b["millijoules"] - a["millijoules"]) / 1000.0


def snapshot(owner, now, log):
    h = log["sessions"][-1]
    h.update(until=log["done"], end=energy(owner.gpus), cost=train.limits(now, SECONDS))
    h["board_joules"] = joules(h["start"], h["end"])
    if sum(c["cost"]["wall_seconds"] for c in log["sessions"]) > SECONDS:
        raise RuntimeError("Cumulative resource limit")


def summarize(payload, active, draw, k, seconds):
    values = torch.stack(payload).cpu().numpy()
    assert len(values) > 0 and np.isfinite(values).all()
    loss, norm = values.T
    return dict(
        step=k,
        updates=len(payload),
        sum_loss=float(loss.sum()),
        active=active,
        draws=draw,
        mean=float(loss.sum() / active),
        clip_events=int((norm > 1).sum()),
        norm_max=float(norm.max()),
        seconds=seconds,
    )


def validate(history, plan):
    n = history["done"]
    assert 0 <= n <= len(plan.batch) and sum(r["updates"] for r in history["curve"]) == n
    p = 0
    for r in history["curve"]:
        a = r["step"]
        assert r["updates"] == a - p and 0 < r["updates"] <= SAMPLE
        assert r["active"] == int(plan.batch[p:a]["active"].sum())
        assert 0 <= r["draws"] <= r["active"]
        p = a
    assert n == p


def execute(owner, now, arm, cursor=None):
    begin = energy(owner.gpus)
    auth = contract(arm)
    root = src.LOCAL / arm
    public = src.PUBLIC / arm
    final = public / "fit.json"
    assert not final.exists()
    plan, cert = train.admit(owner)
    if cursor is None:
        root.mkdir(parents=True, exist_ok=False)
    data = train.Batches.open(plan, owner.device)
    worker = train.Trainer(data, cert, arm)
    net, opt = worker.net, worker.opt
    history = (
        dict(done=0, sessions=[], curve=[]) if cursor is None else restore(net, opt, root, auth, cursor)
    )
    validate(history, plan)
    n = len(plan.batch)
    assert history["done"] % INTERVAL == 0 or history["done"] == n
    history["sessions"].append(
        dict(
            start=begin, after=history["done"], cursor=cursor, invocation=os.environ.get("INVOCATION_ID")
        )
    )
    base_time = perf_counter()
    print("start", arm, history["done"], n, auth["order"], round(base_time - now, 2), flush=True)
    payload = []
    active = draw = 0
    tick = perf_counter()
    for k in range(history["done"], n):
        report, count, strokes = worker.update(k)
        payload.append(report)
        active += count
        draw += strokes
        step = k + 1
        end = step == n
        if step % SAMPLE == 0 or end:
            torch.cuda.synchronize()
            point = summarize(payload, active, draw, step, perf_counter() - tick)
            point["peak"] = torch.cuda.max_memory_allocated()
            history["curve"].append(point)
            history["done"] = step
            print(
                "fit",
                arm,
                step,
                round(point["mean"], 5),
                active,
                draw,
                round(point["seconds"], 2),
                point["peak"],
                round(perf_counter() - now, 1),
                flush=True,
            )
            payload = []
            active = draw = 0
            if step % INTERVAL == 0 or end:
                validate(history, plan)
                snapshot(owner, now, history)
                pin = save(net, opt, root, auth, history)
                print("cursor", arm, step, pin, flush=True)
            tick = perf_counter()
    validate(history, plan)
    totals = {
        k: sum(r[k] for r in history["curve"])
        for k in ("updates", "active", "draws", "clip_events", "seconds")
    }
    assert totals["active"] == cert["plan"]["actions"] and totals["updates"] == n
    assert totals["draws"] == read(src.atlas.RECEIPT)["exposure"]
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert all(int(v["step"].item()) == n for v in opt.state.values())
    assert len(opt.state) == len(list(net.parameters()))
    assert contract(arm) == auth
    target = root / "writer.safetensors"
    part = root / "terminal.part"
    save_file(net.state_dict(), str(part))
    copy = load_file(str(part))
    assert set(copy) == set(net.state_dict())
    assert all(torch.equal(v.cpu(), copy[k]) for k, v in net.state_dict().items())
    os.replace(part, target)
    curve = public / "curve.json"
    write(curve, history["curve"])
    weight = sha(target)
    state = src.state(net)
    snapshot(owner, now, history)
    record = dict(
        **auth,
        **totals,
        weights=weight,
        curve=sha(curve),
        cursor=sha(root / "cursor.json"),
        variant=state,
        sessions=history["sessions"],
        schedule=cert["plan"],
        checked_pixels=totals["draws"] if arm != "repeat" else None,
    )
    write(final, record)
    print("terminal", sha(final), arm, weight, flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("python -m research.glyph_law.fit {repeat,dense,shared} [cursor SHA256]")
    start = perf_counter()
    with job(0.78) as run:
        execute(run, start, *sys.argv[1:])
