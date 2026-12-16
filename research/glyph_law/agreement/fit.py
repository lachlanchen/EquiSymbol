"""Matched practice fits. Only the original writer crosses the release boundary."""

from __future__ import annotations

import sys
import os
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file
import numpy as np

from research.glyph_law import fit as parent, engine as e, inputs as src
from research.glyph_law.agreement import objective as o, trial, material as m, sampler as s
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy

CEILING = 5400
INTERVAL = 1536


def contract(arm, pin):
    if not __debug__ or arm not in m.ARMS or sha(o.PROBE) != pin:
        raise ValueError("Uncertified arm or trial")
    r = read(o.PROBE)
    assert r["protocol"] == m.PROTOCOL and r["bindings"] == o.pins()
    assert r["qualified"] and r["reset"] and r["torch"] == str(torch.__version__)
    assert r["design"]["updates"] == s.STEPS and len(r["observations"]) == 3
    material = m.check(r["material"])
    return dict(
        arm=arm,
        protocol=m.PROTOCOL,
        parent=m.PARENT,
        trial=pin,
        material=r["material"],
        replay=material["replay"],
        order=material["permutation"],
        initial=r["initial"],
        initial_predictor=r["edge"],
        torch=r["torch"],
        slot_weight=0.25,
        replay_weight=0.5,
    )


def snapshot(owner, started, history):
    episode = history["sessions"][-1]
    episode.update(end=energy(owner.gpus), until=history["done"], cost=e.limits(started, CEILING))
    episode["board_joules"] = parent.joules(episode["start"], episode["end"])
    if sum(x["cost"]["wall_seconds"] for x in history["sessions"]) > CEILING:
        raise RuntimeError("Cumulative limit")


def totals(history):
    curve = history["curve"]
    assert [r["step"] for r in curve] == list(range(o.LOG, history["done"] + 1, o.LOG))
    return {
        k: sum(r[k] for r in curve)
        for k in (
            "updates",
            "active",
            "draws",
            "prior",
            "prior_draw",
            "clip",
            "clip_edge",
            "seconds",
        )
    }


def close_packet(metrics, tally, step, seconds):
    a = torch.stack(metrics).cpu().numpy()
    assert len(a) == o.LOG and np.isfinite(a).all()
    gate, strokes, aux, old, gn, head = a.T
    n, draws, prior, seen = map(int, tally)
    assert n == draws + len(a) * s.PACK * 2 and prior >= seen
    return dict(
        step=step,
        updates=len(a),
        active=n,
        draws=draws,
        prior=prior,
        prior_draw=seen,
        gate=float(gate.sum()),
        pictures=float(strokes.sum()),
        slot_mean=float(aux.mean()),
        replay_sum=float(old.sum()),
        nll=float((gate.sum() + strokes.sum()) / n),
        replay_nll=float(old.sum() / prior),
        norm=float(gn.max()),
        edge_norm=float(head.max()),
        clip=int((gn > 1).sum()),
        clip_edge=int((head > 1).sum()),
        seconds=seconds,
        peak=torch.cuda.max_memory_allocated(),
    )


def execute(owner, started, arm, pin, cursor=None):
    opening = energy(owner.gpus)
    auth = contract(arm, pin)
    probe = read(o.PROBE)
    root = m.HOME / arm
    pub = m.PUBLIC / arm
    dest = pub / "fit.json"
    if dest.exists():
        raise FileExistsError(dest)
    archive, pages = trial.data(owner, auth["material"])
    machine = o.Trainer(archive, pages, arm)
    bundle = machine.net
    assert (
        src.state(bundle.student) == auth["initial"]
        and src.state_hash(bundle.edge) == auth["initial_predictor"]
    )
    if cursor is None:
        root.mkdir(parents=True, exist_ok=False)
        history = dict(done=0, sessions=[], curve=[])
    else:
        history = parent.restore(bundle, machine.opt, root, auth, cursor)
    start = history["done"]
    assert start % INTERVAL == 0 and start <= s.STEPS
    totals(history)
    history["sessions"].append(
        dict(start=opening, after=start, cursor=cursor, invocation=os.environ.get("INVOCATION_ID"))
    )
    print("start", arm, start, s.STEPS, auth["order"], round(perf_counter() - started, 2), flush=True)
    metrics = []
    tally = np.zeros(4, dtype=np.int64)
    tick = perf_counter()
    for k in range(start, s.STEPS):
        v, *observations = machine.update(k)
        tally += observations
        metrics.append(v)
        step = k + 1
        if step % o.LOG == 0:
            torch.cuda.synchronize()
            point = close_packet(metrics, tally, step, perf_counter() - tick)
            history["curve"].append(point)
            history["done"] = step
            print(
                "fit",
                arm,
                step,
                round(point["nll"], 6),
                round(point["slot_mean"], 6),
                round(point["replay_nll"], 6),
                point["peak"],
                round(perf_counter() - started, 2),
                flush=True,
            )
            metrics = []
            tally[:] = 0
            if step % INTERVAL == 0:
                snapshot(owner, started, history)
                seal = parent.save(bundle, machine.opt, root, auth, history)
                print("cursor", arm, step, seal, flush=True)
            tick = perf_counter()
    counts = totals(history)
    plan = probe["design"]
    assert history["done"] == s.STEPS
    assert all(counts[k] == plan[k] for k in ("updates", "draws", "active", "prior", "prior_draw"))
    assert len(machine.opt.state) == len(list(bundle.parameters()))
    assert all(int(v["step"].item()) == s.STEPS for v in machine.opt.state.values())
    assert all(torch.isfinite(v).all() for v in bundle.parameters())
    assert contract(arm, pin) == auth
    model = bundle.student
    state = src.state(model)
    assert state["parameters"] == auth["initial"]["parameters"] == 54683238
    assert state["state"] != auth["initial"]["state"]
    tmp = root / "terminal.part"
    save_file(model.state_dict(), str(tmp))
    copy = load_file(str(tmp))
    assert set(copy) == set(model.state_dict())
    assert all(torch.equal(v.cpu(), copy[k]) for k, v in model.state_dict().items())
    target = root / "writer.safetensors"
    os.replace(tmp, target)
    curve = pub / "curve.json"
    write(curve, history["curve"])
    weight = sha(target)
    snapshot(owner, started, history)
    write(
        dest,
        dict(
            **auth,
            **counts,
            weights=weight,
            curve=sha(curve),
            cursor=sha(root / "cursor.json"),
            variant=state,
            sessions=history["sessions"],
            schedule=plan,
            predictor=dict(
                parameters=sum(p.numel() for p in bundle.edge.parameters()),
                state=src.state_hash(bundle.edge),
                retained_for_inference=False,
            ),
        ),
    )
    print("terminal", sha(dest), arm, weight, flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("Supply arm, trial SHA256 and optional recovery cursor SHA256")
    now = perf_counter()
    with job(0.78) as owner:
        execute(owner, now, *sys.argv[1:])
