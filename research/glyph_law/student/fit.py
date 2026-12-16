"""Train compact writers once, excluding the teacher from the export."""

from __future__ import annotations

import os
from dataclasses import asdict
import sys
from time import perf_counter
import torch
import numpy as np
from safetensors.torch import save_file, load_file

from research.glyph_law import fit as base
from research.glyph_law.student import engine as f, trial
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.train_stream_corpus import energy


def contract(arm, trial_pin):
    if not __debug__ or arm not in f.ARMS or sha(f.PROBE) != trial_pin:
        raise ValueError("Supply the selected arm and the full preflight hash")
    report = read(f.PROBE)
    assert report["registered"] == f.PROTOCOL and report["reset"] and report["admitted"]
    assert report["engine"] == f.pins() and report["torch"] == str(torch.__version__)
    assert report["code"] == sha(trial.__file__) and report["arms"] == list(f.ARMS)
    assert report["admission"] == trial.ADMISSION and report["fit_limit"] == trial.FIT_LIMIT
    assert report["spread"] == trial.times() and trial.level(report["probes"])
    docs, primary = trial.approved(report["audits"]["first"], report["audits"]["supplement"])
    assert docs == report["audits"] and primary["initial"] == report["initial"]
    assert report["original"] == primary["source"] and report["design"] == primary["schedule"]
    assert (
        report["original"]["weights"] == f.small.WEIGHTS
        and report["original"]["parent"] == f.small.TEACHER
    )
    return dict(
        arm=arm,
        trial=trial_pin,
        protocol=f.PROTOCOL,
        source=f.old.SOURCE,
        torch=report["torch"],
        fit_code=sha(__file__),
        parent=f.small.TEACHER,
        inherited=f.small.WEIGHTS,
        initial=report["initial"]["state"],
        inventory=f.src.BANK,
        architecture=asdict(f.small.SETTINGS),
        order=report["design"]["ordered"],
        guided=arm == "guided",
        additional=f.PANEL,
        seed=f.SEED,
    )


def summarize(payload, active, draw, k, seconds, arm):
    raw = torch.stack(payload).cpu().double().numpy()
    assert 0 < len(raw) <= base.SAMPLE and np.isfinite(raw).all() and arm in f.ARMS
    hard, hint, stroke, page, norm = raw.T
    assert (hard >= 0).all() and (hint >= 0).all() and (norm >= 0).all()
    assert (
        -1e-5 * draw <= stroke.sum() <= 2.00001 * draw
        and -1e-5 * active <= page.sum() <= 2.00001 * active
    )
    if arm == "solo":
        assert not raw[:, 1:4].any()
        value = hard
    else:
        value = 0.5 * (hard + hint) + 0.1 * (page + stroke)
    return dict(
        step=k,
        updates=len(payload),
        active=active,
        draws=draw,
        supervised=float(hard.sum()),
        hint=float(hint.sum()),
        stroke=float(stroke.sum()),
        page=float(page.sum()),
        mean=float(hard.sum() / active),
        weighted=float(value.sum() / active),
        clip_events=int((norm > 1).sum()),
        norm_max=float(norm.max()),
        seconds=seconds,
    )


def counts(history, plan, design):
    base.validate(history, plan)
    total = {
        k: sum(row[k] for row in history["curve"])
        for k in (
            "updates",
            "active",
            "draws",
            "clip_events",
            "seconds",
            "supervised",
            "hint",
            "stroke",
            "page",
        )
    }
    assert total["updates"] == len(plan.batch) == design["updates"]
    assert total["active"] == design["actions"] and 0 < total["draws"] <= total["active"]
    return dict(total, requests=design["requests"])


def snapshot(owner, now, history):
    session = history["sessions"][-1]
    session.update(
        until=history["done"], end=energy(owner.gpus), cost=f.old.limits(now, trial.FIT_LIMIT)
    )
    session["board_joules"] = base.joules(session["start"], session["end"])
    if sum(s["cost"]["wall_seconds"] for s in history["sessions"]) > trial.FIT_LIMIT:
        raise RuntimeError("All sessions together exceeded the fit allowance")


def execute(owner, now, arm, trial_pin, cursor=None):
    begin = energy(owner.gpus)
    auth = contract(arm, trial_pin)
    root = f.LOCAL / arm
    public = f.PUBLIC / arm
    final = public / "fit.json"
    if final.exists():
        raise FileExistsError("Preserve the first fit")
    f.old.admit(owner)
    report = read(f.PROBE)
    design = report["design"]
    plan, note = f.order()
    assert note == design and f.source() == report["original"]
    data = f.old.Batches.open(plan, owner.device)
    worker = f.Trainer(data, report["original"], arm)
    bundle, opt = worker.net, worker.opt
    assert worker.initial == report["initial"] and worker.initial["state"] == auth["initial"]
    if cursor is None:
        root.mkdir(parents=True, exist_ok=False)
    history = (
        dict(done=0, sessions=[], curve=[])
        if cursor is None
        else base.restore(bundle, opt, root, auth, cursor)
    )
    base.validate(history, plan)
    n = len(plan.batch)
    assert history["done"] % base.INTERVAL == 0 or history["done"] == n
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
        metrics, count, strokes = worker.update(k)
        payload.append(metrics)
        active += count
        draw += strokes
        step = k + 1
        end = step == n
        if step % base.SAMPLE == 0 or end:
            torch.cuda.synchronize()
            point = summarize(payload, active, draw, step, perf_counter() - tick, arm)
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
            if step % base.INTERVAL == 0 or end:
                base.validate(history, plan)
                snapshot(owner, now, history)
                pin = base.save(bundle, opt, root, auth, history)
                print("cursor", arm, step, pin, flush=True)
            tick = perf_counter()
    base.validate(history, plan)
    totals = counts(history, plan, design)
    assert all(torch.isfinite(p).all() for p in bundle.parameters())
    assert len(opt.state) == len(list(bundle.parameters()))
    assert all(int(v["step"].item()) == n for v in opt.state.values())
    if arm == "guided":
        assert all(w.grad is None for w in worker.teacher.parameters())
        assert f.src.state(worker.teacher) == report["original"]["selected"]
    else:
        assert worker.teacher is None
    assert contract(arm, trial_pin) == auth
    net = bundle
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
    state = f.src.state(net)
    assert state["parameters"] == f.small.PARAMETERS
    assert state["state"] != auth["initial"]
    snapshot(owner, now, history)
    write(
        final,
        dict(
            **auth,
            **totals,
            weights=weight,
            curve=sha(curve),
            cursor=sha(root / "cursor.json"),
            variant=state,
            sessions=history["sessions"],
            schedule=design,
            checked_pixels=totals["draws"],
            deployment_teacher=False,
        ),
    )
    print("terminal", sha(final), arm, weight, flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("Supply condition, preflight SHA256 and optional recovery cursor SHA256")
    start = perf_counter()
    with job(0.78) as run:
        execute(run, start, *sys.argv[1:])
