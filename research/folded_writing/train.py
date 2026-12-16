"""Fit exactly one folded writer, on a schedule fixed by the stress test."""

from __future__ import annotations
from time import perf_counter
import gc
import os
import sys

import numpy as np
import torch
from research.glyph_law import fit as common
from research.glyph_law.student import fit as student_fit
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import engine as e

old = e.student.old


def sequence(n):
    return np.linspace(0, n - 1, e.SPREAD).round().astype(int).tolist()


def eligible(result):
    n = result["steps"]
    assert n in (e.FULL, e.SHORT)
    assert result["positions"] == sequence(n) and result["actions"] >= result["draws"] > 0
    assert result["stress"] == sorted(set(result["schedule"]["stress"].values()))
    assert result["schedule"]["updates"] == n
    assert result["gradient_page"] > 0 and result["gradient_decoder"] > 0
    assert result["initial"]["initial"]["state"] != result["discarded"]["state"]
    assert (
        result["discarded"]["parameters"] == result["initial"]["initial"]["parameters"] == e.pen.PEN_SIZE
    )
    assert result["reset"] and result["duration"] > 0
    assert result["projected"] == n * result["duration"] / e.SPREAD
    return result["projected"] < e.ADMIT


def probe(owner, start, meta, n):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    plan, summary = e.original(n)
    data = old.Batches.open(plan, owner.device)
    worker = e.Worker(data, meta)
    initial = worker.check()
    stress = sorted(set(summary["stress"].values()))
    cases = []
    for k in stress:
        r, a, d = worker.update(k)
        cases.append(
            dict(k=k, stats=r.tolist(), actions=a, draws=d, peak=torch.cuda.max_memory_allocated())
        )
    positions = sequence(n)
    torch.cuda.synchronize()
    t = perf_counter()
    batch = []
    actions = draws = 0
    for k in positions:
        report, a, d = worker.update(k)
        batch.append(report)
        actions += a
        draws += d
    torch.cuda.synchronize()
    elapsed = perf_counter() - t
    z = torch.stack(batch)
    assert z.shape == (e.SPREAD, 7) and torch.isfinite(z).all()
    assert worker.check() == initial
    peak = old.limits(start, e.TRIAL_SECONDS)
    discarded = e.student.src.state(worker.net)
    assert all(p.grad is not None for p in worker.net.parameters())
    del worker
    fresh = e.Worker(data, meta)
    reset = initial == fresh.check() and not fresh.opt.state
    r = dict(
        steps=n,
        schedule=summary,
        stress=stress,
        examples=cases,
        positions=positions,
        actions=actions,
        draws=draws,
        duration=elapsed,
        projected=n * elapsed / e.SPREAD,
        initial=initial,
        gradient_page=z[:, 5].mean().item(),
        gradient_decoder=z[:, 6].mean().item(),
        discarded=discarded,
        reset=reset,
        peak=peak,
    )
    print("tested", n, elapsed, r["projected"], eligible(r), flush=True)
    return r


def trial(owner, start, *anchors):
    if e.TRIAL.exists():
        raise FileExistsError("Preserve original timing")
    a = energy(owner.gpus)
    old.admit(owner)
    meta = e.links(*anchors)
    measures = [probe(owner, start, meta, e.FULL)]
    if not eligible(measures[0]):
        measures.append(probe(owner, start, meta, e.SHORT))
        assert all(
            measures[0]["initial"][k] == measures[-1]["initial"][k]
            for k in ("initial", "frozen", "kept")
        ), "Alternative must start from the same weights"
    chosen = measures[-1]["steps"] if eligible(measures[-1]) else 0
    b = energy(owner.gpus)
    assert meta == e.links(*anchors)
    write(
        e.TRIAL,
        dict(
            anchors=anchors,
            meta=meta,
            runs=measures,
            steps=chosen,
            admit=e.ADMIT,
            budget=e.LIMIT,
            cost=old.limits(start, e.TRIAL_SECONDS),
            energy=[a, b],
            joules=common.joules(a, b),
        ),
    )
    print("terminal", sha(e.TRIAL), chosen, flush=True)


def approved(pin):
    if not pin or not __debug__ or sha(e.TRIAL) != pin:
        raise ValueError("Check preflight")
    r = read(e.TRIAL)
    assert r["meta"] == e.links(*r["anchors"])
    assert r["admit"] == e.ADMIT and r["budget"] == e.LIMIT
    runs = r["runs"]
    assert [t["steps"] for t in runs] in ([e.FULL], [e.FULL, e.SHORT])
    assert all(not eligible(t) for t in runs[:-1])
    assert eligible(runs[-1]) and r["steps"] == runs[-1]["steps"]
    return r


def snapshot(run, start, history):
    s = history["sessions"][-1]
    s.update(until=history["done"], end=energy(run.gpus), cost=old.limits(start, e.LIMIT))
    s["board_joules"] = common.joules(s["begin"], s["end"])
    if sum(t["cost"]["wall_seconds"] for t in history["sessions"]) > e.LIMIT:
        raise RuntimeError("Combined session budget exceeded")


def describe(numbers, active, draw, k, seconds):
    z = torch.stack(numbers).cpu().numpy()
    assert z.shape == (len(numbers), 7) and np.isfinite(z).all() and (z[:, 4:] >= 0).all()
    row = student_fit.summarize([v[:5] for v in numbers], active, draw, k, seconds, "guided")
    return dict(
        row,
        page_gradient=float(z[:, 5].mean()),
        decoder_gradient=float(z[:, 6].mean()),
        peak=torch.cuda.max_memory_allocated(),
    )


def fit(run, start, pin, cursor=None):
    root = e.ROOT
    if e.REPORT.exists():
        raise FileExistsError("Preserve original terminal state")
    a = energy(run.gpus)
    old.admit(run)
    trial = approved(pin)
    steps = trial["steps"]
    plan, summary = e.original(steps)
    assert summary == trial["runs"][-1]["schedule"] and len(plan.batch) == steps
    io = old.Batches.open(plan, run.device)
    worker = e.Worker(io, trial["meta"])
    signature = worker.check()
    assert signature == trial["runs"][-1]["initial"]
    net, opt = worker.net, worker.opt
    auth = dict(trial=pin, arm="folded", initial=worker.initial, program=sha(__file__), steps=steps)
    if not cursor:
        root.mkdir(exist_ok=False, parents=True)
        history = dict(done=0, sessions=[], curve=[])
    else:
        history = common.restore(net, opt, root, auth, cursor)
    common.validate(history, plan)
    assert history["done"] % common.INTERVAL == 0 or history["done"] == steps
    history["sessions"].append(
        dict(begin=a, after=history["done"], cursor=cursor, invocation=os.environ.get("INVOCATION_ID"))
    )
    print("opened", history["done"], steps, worker.initial["state"], flush=True)
    n = d = 0
    payload = []
    tick = perf_counter()
    for k in range(history["done"], steps):
        values, active, draws = worker.update(k)
        n += active
        d += draws
        payload.append(values)
        t = k + 1
        if t % common.SAMPLE and t != steps:
            continue
        torch.cuda.synchronize()
        item = describe(payload, n, d, t, perf_counter() - tick)
        history["done"] = t
        history["curve"].append(item)
        print(
            "fit",
            t,
            round(item["mean"], 5),
            round(item["weighted"], 5),
            n,
            d,
            round(item["seconds"], 2),
            round(item["page_gradient"], 6),
            item["peak"],
            round(perf_counter() - start, 2),
            flush=True,
        )
        payload = []
        n = d = 0
        if t % common.INTERVAL == 0 or t == steps:
            common.validate(history, plan)
            snapshot(run, start, history)
            print("cursor", t, common.save(net, opt, root, auth, history), flush=True)
        tick = perf_counter()
    totals = student_fit.counts(history, plan, summary)
    assert history["done"] == steps == totals["updates"]
    assert all(int(v["step"].item()) == steps for v in opt.state.values())
    assert len(opt.state) == e.pen.unique(net)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert worker.check() == signature and trial == approved(pin)
    state = e.student.src.state(net)
    assert state["parameters"] == e.pen.PEN_SIZE and state["state"] != worker.initial["state"]
    output = root / "writer.safetensors"
    build = root / "writer.temp"
    build.write_bytes(e.pen.pack(net))
    mark = sha(build)
    replay = e.pen.restore(build.read_bytes(), mark, worker.reader, e.student.src.pictures())
    assert e.student.src.state(replay) == state
    assert worker.check() == signature and replay.page.request.encoder is worker.reader.layer.encoder
    build.replace(output)
    snapshot(run, start, history)
    write(e.PUBLIC / "curve.json", history["curve"])
    write(
        e.REPORT,
        dict(
            **auth,
            totals=totals,
            variant=state,
            reader=worker.reader.fit,
            weights=mark,
            teacher=e.student.small.WEIGHTS,
            history=sha(e.PUBLIC / "curve.json"),
            sessions=history["sessions"],
        ),
    )
    print("weights", mark, flush=True)
    print("terminal", sha(e.REPORT), flush=True)


def validated(pin):
    if not pin or not __debug__ or sha(e.REPORT) != pin:
        raise ValueError("Require the authenticated terminal release")
    result = read(e.REPORT)
    pre = approved(result["trial"])
    assert result["arm"] == "folded" and sha(__file__) == result["program"]
    assert result["initial"] == pre["runs"][-1]["initial"]["initial"]
    assert sha(e.PUBLIC / "curve.json") == result["history"]
    curve = read(e.PUBLIC / "curve.json")
    assert result["totals"]["updates"] == result["steps"] == pre["steps"] == curve[-1]["step"]
    for v in ("updates", "active", "draws"):
        assert sum(x[v] for x in curve) == result["totals"][v]
    assert result["reader"] == pre["meta"]["reader_weights"]
    assert result["teacher"] == e.student.small.WEIGHTS
    assert result["weights"] == sha(e.ROOT / "writer.safetensors")
    assert result["variant"]["parameters"] == e.pen.PEN_SIZE
    return result


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd not in ("trial", "fit"):
        raise ValueError("Supply trial or fit and signed keys")
    t = perf_counter()
    with job(0.78) as owner:
        (trial if cmd == "trial" else fit)(owner, t, *args)
