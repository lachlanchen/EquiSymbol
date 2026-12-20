"""A common course, a discarded preflight and three last-step continuations."""

from __future__ import annotations

import gc
import os
import sys
from time import perf_counter

import numpy as np
import torch

from research.glyph_law import fit as common
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import engine as e

c, old, aux = e.c, e.student.old, e.aux
TRIAL = c.HERE / "trial.json"
ADMIT = 6000
LIMIT = 7200
PREFLIGHT = 1800
SPREAD = 192


def release(mode):
    if mode not in aux.MODES:
        raise ValueError("Unknown arm")
    return c.HERE / mode / "fit.json"


def weight(mode):
    release(mode)
    return c.PRIVATE / mode / "writer.safetensors"


def evenly(n):
    if n < SPREAD:
        raise ValueError("Incomplete course")
    return np.linspace(0, n - 1, SPREAD).round().astype(int).tolist()


def rehearsal(plan, extra):
    # Check both lanes and all three collections with modest examples, chosen by
    # training geometry alone. Also try every registered resource extreme.
    b = plan.batch
    good = (b["n"] >= 8) & (b["n"] <= 96)
    narrow = {
        f"{corpus}-{lang}": int(
            np.flatnonzero(
                good & (extra["corpus"] == j + 1) & (extra["destination"] == k + 1)
            )[0]
        )
        for j, corpus in enumerate(c.NAMES)
        for k, lang in enumerate(c.ORDER)
    }
    return narrow, sorted(set(c.stress(plan, extra).values()) | set(narrow.values()))


def summarize(block, counts, step, seconds):
    active, draws, compared = counts
    assert active >= draws >= 0 and active > 0 and seconds > 0
    v = torch.stack(block)
    assert v.shape == (len(block), len(e.NAMES))
    assert torch.isfinite(v).all()
    z = dict(zip(e.NAMES, v.sum(0).tolist(), strict=True))
    for name in (
        "request_hits",
        "joint_hits",
        "sign_hits",
        "sign_ties",
        "marginal_hits",
    ):
        assert 0 <= z[name] == int(z[name]) <= compared
        z[name] = int(z[name])
    assert z["sign_hits"] + z["sign_ties"] <= compared
    assert abs(z["joint_gain"] - z["identity_gain"] - z["sign_gain"]) <= 5e-6 * max(
        compared, 1
    )
    z.update(
        step=step,
        updates=len(block),
        active=active,
        draws=draws,
        compared=compared,
        seconds=seconds,
        peak=torch.cuda.max_memory_allocated(),
        clip_events=int((v[:, -2] > 1).sum().item()),
        predictor_clips=int((v[:, -1] > 1).sum().item()),
        predictor_steps=int((v[:, -1] > 0).sum().item()),
    )
    return z


def stats(rows):
    keys = (
        "updates",
        "active",
        "draws",
        "compared",
        "clip_events",
        "predictor_clips",
        "predictor_steps",
        "seconds",
        *e.NAMES,
    )
    z = {k: sum(r[k] for r in rows) for k in keys}
    assert z["writer_norm"] > 0 and z["predictor_norm"] > 0
    n, a = z["compared"], z["active"]
    out = dict(
        practice_loss=(
            0.5 * (z["supervised"] + z["transferred"])
            + 0.1 * (z["visual"] + z["context"])
        )
        / a,
        auxiliary=z["aux_nll"] / n,
        scaled_contribution=z["scaled"] / a,
    )
    out.update({k: z[k] / n for k in e.NAMES[4:14]})
    return dict(**z, per=out)


def try_one(owner, start, data, extra, meta, mode):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    plan = data.plan
    n = len(plan.batch)
    worker = e.Student(data, extra, meta, mode)
    initial = worker.check()
    narrow, stress = rehearsal(plan, extra)
    checks = []
    for k in stress:
        row, active, draws, compared, report = worker.update(
            k, audit=k in narrow.values()
        )
        checks.append(
            dict(
                step=k,
                values=row.tolist(),
                active=active,
                draws=draws,
                compared=compared,
                report=report,
                peak=torch.cuda.max_memory_allocated(),
            )
        )
    print("stress", mode, len(stress), torch.cuda.max_memory_allocated(), flush=True)
    positions = evenly(n)
    torch.cuda.synchronize()
    t = perf_counter()
    payload = []
    counts = [0, 0, 0]
    for k in positions:
        values, a, d, b, empty = worker.update(k)
        assert not empty
        counts[0] += a
        counts[1] += d
        counts[2] += b
        payload.append(values)
    torch.cuda.synchronize()
    sec = perf_counter() - t
    summary = summarize(payload, counts, SPREAD, sec)
    assert worker.check() == initial
    discarded = e.student.src.state(worker.net)
    cost = old.limits(start, PREFLIGHT)
    del worker
    fresh = e.Student(data, extra, meta, mode)
    reset = initial == fresh.check() and not fresh.opt.state
    r = dict(
        mode=mode,
        initial=initial,
        discarded=discarded,
        reset=reset,
        narrow=narrow,
        stress=checks,
        positions=positions,
        sample=summary,
        steps=n,
        projected=n * sec / SPREAD,
        cost=cost,
    )
    print("timed", mode, n, sec, r["projected"], flush=True)
    return r


def eligible(runs, bindings, course):
    assert list(r["mode"] for r in runs) == list(aux.MODES)
    n = course["schedule"]["updates"]
    first = runs[0]
    for r in runs:
        assert r["reset"] and r["initial"] == first["initial"]
        assert r["initial"]["writer_parameters"] == e.pen.PEN_SIZE
        assert r["discarded"]["parameters"] == e.pen.PEN_SIZE
        assert r["discarded"]["state"] != bindings["state"]["state"]
        assert r["narrow"] == first["narrow"] and len(r["narrow"]) == 6
        expected = set(course["stress"].values()) | set(r["narrow"].values())
        assert sorted(expected) == [s["step"] for s in r["stress"]]
        for b in r["stress"]:
            if b["step"] in r["narrow"].values():
                assert len(b["report"]) == 2
                for check in b["report"]:
                    assert check["isolation"] and check["real"] >= aux.MINIMUM
                    assert (check["source_gradient"] == 0) == (r["mode"] == "practice")
                    assert check["flip_error"] < 0.0001
            else:
                assert not b["report"]
        b = r["sample"]
        assert (
            b["updates"] == SPREAD and b["writer_norm"] > 0 and b["predictor_norm"] > 0
        )
        for k in ("active", "draws", "compared"):
            assert b[k] == first["sample"][k] > 0
        if r["mode"] == "mean":
            assert (
                b["joint_hits"] == b["sign_hits"] == 0
                and b["sign_ties"] == b["compared"]
            )
        assert r["positions"] == evenly(n) and r["steps"] == n
        assert r["projected"] == n * b["seconds"] / SPREAD and b["seconds"] > 0
    # Predeclared decision uses the full signed objective.
    return runs[-1]["projected"] < ADMIT


def trial(owner, start, schedule, fit, decision):
    if TRIAL.exists():
        raise FileExistsError("Preserve original trial")
    a = energy(owner.gpus)
    old.admit(owner)
    anchors = [schedule, fit, decision]
    meta = e.binding(*anchors)
    plan, extra = c.restored(schedule)
    data = old.Batches.open(plan, owner.device)
    runs = [try_one(owner, start, data, extra, meta, mode) for mode in aux.MODES]
    assert meta == e.binding(*anchors)
    admitted = eligible(runs, meta, read(c.OUT))
    b = energy(owner.gpus)
    write(
        TRIAL,
        dict(
            anchors=anchors,
            meta=meta,
            runs=runs,
            admitted=admitted,
            limit=LIMIT,
            admit=ADMIT,
            cost=old.limits(start, PREFLIGHT),
            energy=[a, b],
            joules=common.joules(a, b),
        ),
    )
    print("terminal", sha(TRIAL), admitted, flush=True)


def approved(pin):
    if not __debug__ or not pin or sha(TRIAL) != pin:
        raise ValueError("Check original preflight")
    t = read(TRIAL)
    assert t["meta"] == e.binding(*t["anchors"])
    assert t["limit"] == LIMIT and t["admit"] == ADMIT
    assert t["admitted"] and eligible(t["runs"], t["meta"], read(c.OUT))
    return t


def snapshot(owner, start, history):
    s = history["sessions"][-1]
    s.update(
        until=history["done"], end=energy(owner.gpus), cost=old.limits(start, LIMIT)
    )
    s["board_joules"] = common.joules(s["begin"], s["end"])
    if sum(t["cost"]["wall_seconds"] for t in history["sessions"]) > LIMIT:
        raise RuntimeError("Combined time budget exceeded")


def verify_totals(curve, plan, extra, mode):
    common.validate(dict(done=len(plan.batch), curve=curve), plan)
    profile = read(c.OUT)
    assert profile["schedule"] == plan.describe()
    totals = stats(curve)
    q = profile["schedule"]
    assert totals["active"] == q["actions"] and totals["updates"] == q["updates"]
    assert totals["compared"] == profile["audit"]["compared"]
    n = plan.batch["n"].astype("i4")
    predicted = (extra["target"] > 0) & (n >= 2 * aux.MINIMUM - 1)
    assert totals["predictor_steps"] == int(predicted.sum())
    if mode == "mean":
        assert (
            totals["joint_hits"] == totals["sign_hits"] == 0
            and totals["sign_ties"] == totals["compared"]
        )
    p = 0
    for row in curve:
        t = row["step"]
        assert row["predictor_steps"] == int(predicted[p:t].sum())
        parts = [n[p:t] // 2, (n[p:t] + 1) // 2]
        assert row["compared"] == sum(
            int(v[(v >= aux.MINIMUM) & predicted[p:t]].sum()) for v in parts
        )
        p = t
    return dict(totals, requests=q["requests"])


def fit(owner, start, mode, pin, cursor=None):
    output = weight(mode)
    report = release(mode)
    if report.exists():
        raise FileExistsError("Preserve terminal state")
    a = energy(owner.gpus)
    old.admit(owner)
    trial = approved(pin)
    meta = trial["meta"]
    plan, extra = c.restored(meta["schedule"])
    io = old.Batches.open(plan, owner.device)
    worker = e.Student(io, extra, meta, mode)
    signature = worker.check()
    assert signature == trial["runs"][0]["initial"]
    steps = len(plan.batch)
    root = output.parent
    net, opt = worker.trainable, worker.opt
    auth = dict(
        trial=pin, arm=mode, initial=worker.initial, program=sha(__file__), steps=steps
    )
    if not cursor:
        root.mkdir(exist_ok=False, parents=True)
        history = dict(done=0, sessions=[], curve=[])
    else:
        history = common.restore(net, opt, root, auth, cursor)
    common.validate(history, plan)
    assert history["done"] % common.INTERVAL == 0 or history["done"] == steps
    history["sessions"].append(
        dict(
            begin=a,
            after=history["done"],
            cursor=cursor,
            invocation=os.getenv("INVOCATION_ID"),
        )
    )
    print("opened", mode, history["done"], steps, worker.initial, flush=True)
    payload = []
    counts = [0, 0, 0]
    tick = perf_counter()
    for k in range(history["done"], steps):
        values, active, draws, compared, checks = worker.update(k)
        assert not checks
        counts[0] += active
        counts[1] += draws
        counts[2] += compared
        payload.append(values)
        t = k + 1
        if t % common.SAMPLE and t != steps:
            continue
        torch.cuda.synchronize()
        item = summarize(payload, counts, t, perf_counter() - tick)
        history["done"] = t
        history["curve"].append(item)
        m = max(1, item["compared"])
        print(
            "fit",
            mode,
            t,
            round(item["supervised"] / item["active"], 5),
            round(item["aux_nll"] / m, 5),
            item["marginal_hits"],
            item["sign_hits"],
            item["compared"],
            round(item["seconds"], 2),
            item["peak"],
            round(perf_counter() - start, 2),
            flush=True,
        )
        payload = []
        counts = [0, 0, 0]
        if t % common.INTERVAL == 0 or t == steps:
            common.validate(history, plan)
            snapshot(owner, start, history)
            print("cursor", t, common.save(net, opt, root, auth, history), flush=True)
        tick = perf_counter()
    curve = history["curve"]
    totals = verify_totals(curve, plan, extra, mode)
    assert history["done"] == steps
    for group in opt.param_groups:
        expected = totals["predictor_steps"] if group["kind"] == "predictor" else steps
        assert all(
            int(opt.state[p]["step"].item()) == expected for p in group["params"]
        )
    assert len(opt.state) == len(list(net.parameters()))
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert worker.check() == signature and trial == approved(pin)
    state = e.student.src.state(worker.net)
    assert state["parameters"] == e.pen.PEN_SIZE and state != meta["state"]
    build = root / "writer.temp"
    build.write_bytes(e.pen.pack(worker.net))
    digest = sha(build)
    replay = e.pen.restore(build.read_bytes(), digest, e.student.src.pictures())
    assert e.student.src.state(replay) == state
    assert e.pen.check(replay) == e.pen.check(worker.net)
    if output.exists() and sha(output) != digest:
        raise FileExistsError("Different completion at the same address")
    build.replace(output)
    snapshot(owner, start, history)
    path = report.parent / "curve.json"
    write(path, curve)
    write(
        report,
        dict(
            **auth,
            totals=totals,
            variant=state,
            parent=meta["weights"],
            teacher=meta["teacher"],
            weights=digest,
            history=sha(path),
            sessions=history["sessions"],
        ),
    )
    print("weights", mode, digest, flush=True)
    print("terminal", sha(report), flush=True)


def validated(mode, pin, *, trial=None):
    file = release(mode)
    if not __debug__ or not pin or pin != sha(file):
        raise ValueError("Check terminal writer receipt")
    f = read(file)
    if trial is None:
        trial = approved(f["trial"])
    else:
        assert sha(TRIAL) == f["trial"] and read(TRIAL) == trial
    assert trial["admitted"]
    assert f["arm"] == mode and f["program"] == sha(__file__)
    assert f["initial"] == trial["runs"][0]["initial"]["initial"]
    meta = trial["meta"]
    assert f["teacher"] == meta["teacher"] and f["parent"] == meta["weights"]
    assert (
        f["weights"] == sha(weight(mode))
        and f["variant"]["parameters"] == e.pen.PEN_SIZE
    )
    plan, extra = c.restored(meta["schedule"])
    assert f["steps"] == len(plan.batch)
    source = file.parent / "curve.json"
    assert sha(source) == f["history"]
    assert verify_totals(read(source), plan, extra, mode) == f["totals"]
    assert f["sessions"][-1]["until"] == f["steps"]
    return f


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command not in ("trial", "fit"):
        raise ValueError("Supply trial or fit")
    start = perf_counter()
    with job(0.78) as run:
        (trial if command == "trial" else fit)(run, start, *args)
