"""Matched future-change continuations. Exports only the trained student."""

from __future__ import annotations

import os
import sys
from time import perf_counter
import torch
import numpy as np
from safetensors.torch import save_file, load_file

from research.glyph_law import fit as base
from research.glyph_law.future import engine as f, trial
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.train_stream_corpus import energy


def contract(arm, trial_pin):
    if not __debug__ or arm not in f.ARMS or sha(f.PROBE) != trial_pin:
        raise ValueError("Supply a registered condition and an authenticated preflight")
    report = read(f.PROBE)
    assert report["registered"] == f.PROTOCOL and report["admitted"] and report["reset"]
    assert report["code"] == sha(trial.__file__)
    assert report["engine"] == f.pins() and report["torch"] == str(torch.__version__)
    assert report["original"] == f.source(report["original"]["parent"])
    assert report["arms"] == list(f.ARMS) and report["input"] == f.old.SOURCE
    design = report["selected"]
    assert design["updates"] == trial.level(
        max(v["seconds"] / v["updates"] for v in report["probes"].values())
    )
    return dict(
        arm=arm,
        trial=trial_pin,
        forecast=report["registered"],
        source=f.old.SOURCE,
        torch=report["torch"],
        fit_code=sha(__file__),
        parent=report["original"]["parent"],
        initial=report["original"]["initial"],
        initial_predictor=report["initial_predictor"],
        order=design["ordered"],
        horizon=8,
        coefficient=0.5,
    )


def summarize(payload, active, draw, k, seconds):
    a = torch.stack(payload).double().cpu().numpy()
    assert len(a) > 0 and np.isfinite(a).all()
    loss, distance, eligible, shifted, norm, head = a.T
    count = int(eligible.sum())
    assert 0 <= shifted.sum() <= count <= active and -1e-3 <= distance.sum() <= 2 * count + 1e-3
    return dict(
        step=k,
        updates=len(a),
        active=active,
        draws=draw,
        eligible=count,
        moved=int(shifted.sum()),
        sum_loss=float(loss.sum()),
        distance=float(distance.sum()),
        mean=float(loss.sum() / active),
        weighted=float((loss.sum() + 0.5 * distance.sum()) / active),
        cosine=float(1 - distance.sum() / count) if count else None,
        norm_max=float(norm.max()),
        clip_events=int((norm > 1).sum()),
        predictor_norm_max=float(head.max()),
        predictor_clip_events=int((head > 1).sum()),
        seconds=seconds,
    )


def counts(history, plan, expected, arm):
    base.validate(history, plan)
    totals = {
        k: sum(row[k] for row in history["curve"])
        for k in (
            "updates",
            "active",
            "draws",
            "eligible",
            "moved",
            "clip_events",
            "predictor_clip_events",
            "seconds",
        )
    }
    assert totals["updates"] == len(plan.batch)
    assert all(totals[k] == expected[k] for k in ("active", "draws", "eligible"))
    assert totals["moved"] == (expected["rotatable"] if arm == "displaced" else 0)
    return totals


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
    design = report["selected"]
    plan, note = f.order(design["updates"])
    assert all(design[k] == v for k, v in note.items())
    data = f.old.Batches.open(plan, owner.device)
    worker = f.Trainer(data, report["original"], arm)
    bundle, opt = worker.net, worker.opt
    assert f.src.state_hash(bundle.predict) == auth["initial_predictor"]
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
            if step % base.INTERVAL == 0 or end:
                base.validate(history, plan)
                base.snapshot(owner, now, history)
                pin = base.save(bundle, opt, root, auth, history)
                print("cursor", arm, step, pin, flush=True)
            tick = perf_counter()
    base.validate(history, plan)
    totals = counts(history, plan, design["counts"], arm)
    assert all(torch.isfinite(p).all() for p in bundle.parameters())
    assert len(opt.state) == len(list(bundle.parameters()))
    assert all(int(v["step"].item()) == n for v in opt.state.values())
    assert all(w.grad is None for w in worker.teacher.parameters())
    assert f.src.state(worker.teacher) == report["original"]["variant"]
    assert contract(arm, trial_pin) == auth
    net = bundle.student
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
    assert state["parameters"] == report["original"]["variant"]["parameters"]
    assert state["state"] != report["original"]["variant"]["state"]
    base.snapshot(owner, now, history)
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
            predictor=dict(
                parameters=sum(x.numel() for x in bundle.predict.parameters()),
                state=f.src.state_hash(bundle.predict),
                retained_for_inference=False,
            ),
        ),
    )
    print("terminal", sha(final), arm, weight, flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("Supply condition, preflight SHA256 and optional recovery cursor SHA256")
    start = perf_counter()
    with job(0.78) as run:
        execute(run, start, *sys.argv[1:])
