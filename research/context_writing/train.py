"""Train both visual continuations with identical pages, crops, feedback and actions."""

import gc
import os
import sys
from time import perf_counter

import numpy as np
import torch

from research.glyph_law import fit as old
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import engine as e, reserve as data


def paths(arm):
    if arm not in e.ARMS:
        raise ValueError("Choose the documented reading route")
    return data.PUBLIC / arm, data.LOCAL / arm


def schedule():
    return np.linspace(0, e.STEPS - 1, e.SPREAD).round().astype(int).tolist()


def admit(results):
    return set(results) == set(e.ARMS) and all(
        d["start_identical"] and d["updates"] == e.SPREAD and 0 < d["projection"] < e.QUALIFY
        for d in results.values()
    )


def trial(owner, start, *seals):
    if e.TRIAL.exists():
        raise FileExistsError("Preserve original trial")
    a = energy(owner.gpus)
    meta = e.links(*seals)
    stream = e.batches(owner, meta)
    sweep = schedule()
    stress = sorted(set(meta["plan"]["stress"].values()))
    records = {}
    for arm in e.ARMS:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        worker = e.Trainer(stream, meta, arm, check=True)
        values = e.stress(worker, stress, sweep)
        assert values["initial"] != values["discarded"]
        del worker
        values.update(meter=e.student.old.limits(start, e.TRIAL_SECONDS))
        records[arm] = values
        print("trial", arm, values["seconds"], values["projection"], flush=True)
    r, s = records.values()
    for k in ("initial", "frozen", "actions", "draws"):
        assert r[k] == s[k]
    assert all(
        x["step"] == y["step"] and x["actions"] == y["actions"] and x["draws"] == y["draws"]
        for x, y in zip(r["stress"], s["stress"], strict=True)
    )
    # Reset by reconstruction from the independently committed starting states.
    for arm in e.ARMS:
        other = e.Trainer(stream, meta, arm)
        assert other.initial == r["initial"] and other.unchanged() == r["frozen"] and not other.opt.state
        del other
    assert meta == e.links(*seals)
    b = energy(owner.gpus)
    write(
        e.TRIAL,
        dict(
            anchors=seals,
            meta=meta,
            preparation=sha(__file__),
            positions=sweep,
            extreme=stress,
            records=records,
            initial=r["initial"],
            frozen=r["frozen"],
            reset=True,
            admitted=admit(records),
            energy=[a, b],
            joules=old.joules(a, b),
            cost=e.student.old.limits(start, e.TRIAL_SECONDS),
        ),
    )
    print("trial complete", admit(records), sha(e.TRIAL), flush=True)


def approve(pin):
    if not __debug__ or sha(e.TRIAL) != pin:
        raise ValueError("Require independent preflight seal")
    trial = read(e.TRIAL)
    assert trial["preparation"] == sha(__file__) and trial["meta"] == e.links(*trial["anchors"])
    assert trial["positions"] == schedule() and trial["reset"]
    assert trial["admitted"] and admit(trial["records"])
    return trial


def describe(payload, active, draws, until, duration):
    values = torch.stack(payload).cpu().double().numpy()
    assert 1 <= len(values) <= old.SAMPLE and values.shape[1] == 3 and np.isfinite(values).all()
    assert (values >= 0).all() and 0 <= draws <= active
    loss, norm, bridge = values.T
    return dict(
        step=until,
        updates=len(values),
        active=active,
        draws=draws,
        loss=float(loss.sum()),
        per_action=float(loss.sum() / active),
        seconds=duration,
        clip=int((norm > 1).sum()),
        max_norm=float(norm.max()),
        mean_bridge=float(bridge.mean()),
        gpu_peak=torch.cuda.max_memory_allocated(),
    )


def check_budget(run, start, history):
    s = history["sessions"][-1]
    s.update(until=history["done"], end=energy(run.gpus), cost=e.student.old.limits(start, e.ALLOWANCE))
    s["joules"] = old.joules(s["begin"], s["end"])
    if sum(x["cost"]["wall_seconds"] for x in history["sessions"]) > e.ALLOWANCE:
        raise RuntimeError("Cumulative budget across runs exceeded")


def summarize(steps, design):
    totals = {k: sum(int(s[k]) for s in steps) for k in ("active", "draws", "updates", "clip")}
    assert totals["updates"] == e.STEPS == design["updates"]
    assert totals["active"] == design["actions"] and 0 < totals["draws"] <= totals["active"]
    return dict(**totals, requests=design["requests"], supervised=sum(x["loss"] for x in steps))


def train(run, start, arm, pin, cursor=None):
    begin = energy(run.gpus)
    pub, root = paths(arm)
    end = pub / "fit.json"
    if end.exists():
        raise FileExistsError("Preserve the complete fit")
    cert = approve(pin)
    meta = cert["meta"]
    io = e.batches(run, meta)
    worker = e.Trainer(io, meta, arm)
    net, opt = worker.net, worker.opt
    assert cert["initial"] == worker.initial and worker.unchanged() == cert["frozen"]
    cfg = dict(trial=pin, arm=arm, meta=meta, initial=worker.initial, code=sha(__file__))
    if not cursor:
        root.mkdir(parents=True, exist_ok=False)
        hist = dict(done=0, sessions=[], curve=[])
    else:
        hist = old.restore(net, opt, root, cfg, cursor)
    plan = io.plan
    old.validate(hist, plan)
    assert hist["done"] % old.INTERVAL == 0 or hist["done"] == e.STEPS
    hist["sessions"].append(
        dict(begin=begin, cursor=cursor, after=hist["done"], invocation=os.environ.get("INVOCATION_ID"))
    )
    print("start", arm, hist["done"], len(plan.batch), meta["plan"]["order"], flush=True)
    payload = []
    active = draw = 0
    tick = perf_counter()
    for k in range(hist["done"], e.STEPS):
        costs, count, strokes = worker.update(k)
        payload.append(costs)
        active += count
        draw += strokes
        step = k + 1
        terminal = step == e.STEPS
        if step % old.SAMPLE == 0 or terminal:
            torch.cuda.synchronize()
            cell = describe(payload, active, draw, step, perf_counter() - tick)
            hist["curve"].append(cell)
            hist["done"] = step
            print(
                "fit",
                arm,
                step,
                round(cell["per_action"], 5),
                active,
                draw,
                round(cell["seconds"], 2),
                round(cell["mean_bridge"], 5),
                cell["gpu_peak"],
                round(perf_counter() - start, 1),
                flush=True,
            )
            payload = []
            active = draw = 0
            if step % old.INTERVAL == 0 or terminal:
                old.validate(hist, plan)
                check_budget(run, start, hist)
                checkpoint = old.save(net, opt, root, cfg, hist)
                print("cursor", arm, step, checkpoint, flush=True)
            tick = perf_counter()
    old.validate(hist, plan)
    n = hist["done"]
    assert n == e.STEPS and len(opt.state) == len(list(net.parameters()))
    assert all(int(v["step"].item()) == n for v in opt.state.values())
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert worker.unchanged() == cert["frozen"]
    assert approve(pin) == cert
    assert net.page.bridge.weight.norm() > 0
    totals = summarize(hist["curve"], meta["plan"])
    target = root / "writer.safetensors"
    part = root / "terminal.part"
    blob = e.writing.pack(net)
    part.write_bytes(blob)
    model = e.writing.restore(part.read_bytes(), sha(part), worker.reader, arm, e.student.src.pictures())
    signature = e.student.src.state(net)
    assert signature == e.student.src.state(model)
    assert (
        signature["state"] != worker.initial["state"] and signature["parameters"] == e.writing.PEN_SIZE
    )
    os.replace(part, target)
    curve = pub / "curve.json"
    write(curve, hist["curve"])
    check_budget(run, start, hist)
    report = dict(
        **cfg,
        **totals,
        weights=sha(target),
        bytes=target.stat().st_size,
        added=e.writing.ADDED,
        bridge_norm=float(net.page.bridge.weight.detach().norm()),
        reader_unchanged=cert["frozen"],
        state=signature,
        sessions=hist["sessions"],
        curve=sha(curve),
        cursor=sha(root / "cursor.json"),
        checked_pixels=totals["draws"],
    )
    write(end, report)
    assert validated(arm, sha(end), pin) == report
    print("terminal", arm, report["weights"], sha(end), flush=True)


def validated(arm, digest, trial_pin):
    pub, root = paths(arm)
    if not __debug__ or sha(pub / "fit.json") != digest:
        raise ValueError("Supply the complete run receipt")
    probe = approve(trial_pin)
    doc = read(pub / "fit.json")
    assert doc["code"] == sha(__file__) and doc["trial"] == trial_pin and doc["arm"] == arm
    assert doc["initial"] == probe["initial"] and doc["meta"] == probe["meta"]
    assert doc["reader_unchanged"] == probe["frozen"]
    assert doc["weights"] == sha(root / "writer.safetensors") and doc["curve"] == sha(pub / "curve.json")
    assert doc["cursor"] == sha(root / "cursor.json")
    curve = read(pub / "curve.json")
    design = doc["meta"]["plan"]
    assert all(doc[k] == v for k, v in summarize(curve, design).items())
    assert doc["checked_pixels"] == doc["draws"] and doc["bridge_norm"] > 0
    assert doc["state"]["parameters"] == e.writing.PEN_SIZE
    return doc


if __name__ == "__main__":
    if sys.argv[1] not in ("trial", "fit"):
        raise SystemExit("Supply trial or fit with authenticated inputs")
    start = perf_counter()
    with job(0.78) as run:
        (trial if sys.argv[1] == "trial" else train)(run, start, *sys.argv[2:])
