"""Train against observable writing, changing only how an action is credited."""

from __future__ import annotations
import gc
import math
import os
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save_file, load_file
import torch

from equisymbol.glyph_composition import Composer, log_mass
from research import train_stream_glance as io
from research.one_field import common as c
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import source as d, material as m


PROTOCOL = "03392b43f433b79db12ddfb231cde21430e6df4d284949844ab9fb2de5c5b399"
COURSE = "764af7975a366d1d57c4d0f4507487f9a5e98f6dc6fd1a89ae70bea5bf87e08b"
TRAIN = "c887eced44e3586e6635bd38326774140cfdf3f384de5661dbee9b6cfa13858a"
TRIAL = d.OUT / "trial.json"
ARMS = ("combined", "first")
FIXED = {
    str(d.OUT / "dictionary.json"): "3b332177c432e420d24ec6378a44d86137e9087f726e1331d4b813409c752be4",
    str(d.OUT / "sources.json"): "8b6144bcec7497bf3991acacc1505ba46395afe47bf13a6acd672a90e393fc5f",
    str(d.OUT / "questions.md"): "ef982aea1bcb029aed5633cde91b2abcb8afa2878623541dd62716c62c489266",
    "evidence/stream-v1/visual-subjects/illustrations.json": "d0288b100e153df000d54857fe3842a1b568cbfbc41fe82499456122392ced8b",
}
PROFILE = d.OUT / "schedule.json"
FILES = [
    "equisymbol/glyph_composition.py",
    "equisymbol/visible_spans.py",
    "research/glyph_composition/source.py",
    "research/glyph_composition/material.py",
    "research/glyph_composition/learn.py",
    "research/one_field/common.py",
    "research/stream_runtime.py",
    "research/stream_foreign_features.py",
    "research/train_stream_glance.py",
    "research/train_stream_corpus.py",
    "research/glyph_law/inputs.py",
    "research/stream_legend.py",
]


def binding():
    if (
        not __debug__
        or sha(PROFILE) != COURSE
        or sha(d.OUT / "fit.md") != PROTOCOL
        or {p: sha(p) for p in FIXED} != FIXED
    ):
        raise ValueError("Verify the prior course, samples and training rules")
    checks = read(PROFILE)["bindings"]
    if checks["inputs"] != TRAIN or checks["code"] != {p: sha(p) for p in checks["code"]}:
        raise ValueError("Different packing or scoring rule")
    return dict(
        inputs=TRAIN,
        course=COURSE,
        procedure=PROTOCOL,
        implementation={k: sha(k) for k in FILES},
        populations=FIXED,
    )


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Unknown training condition")
    return d.OUT / (arm + ".json"), d.HOME / arm


def start(device):
    torch.manual_seed(m.SEED)
    net = Composer().to(device)
    assert sum(p.numel() for p in net.parameters()) == m.ENTRIES
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0007, betas=(0.9, 0.98), weight_decay=0.03, fused=device.type == "cuda"
    )
    return net, opt


def rate(i, total):
    warm = math.ceil(0.05 * total)
    phase = max(0, i - warm) / (total - warm)
    return 0.0007 * (i / warm if i <= warm else 0.53 + 0.47 * math.cos(math.pi * phase))


def loss(net, f, steps, combine):
    with torch.autocast(device_type=f.obs.device.type, dtype=torch.bfloat16, enabled=f.obs.is_cuda):
        scores = net(f.obs, f.length, f.history, f.width[:, :-1])
    lp = log_mass(scores, f.valid, f.width, f.starts, f.count, f.literal, combine=combine)
    return -lp.masked_fill(~f.live, 0.0).sum() / steps


def step(net, opt, arm, i, total, data, p):
    opt.param_groups[0]["lr"] = rate(i, total)
    opt.zero_grad(set_to_none=True)
    cost = loss(net, data(p), p.steps, arm == "combined")
    cost.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
    opt.step()
    return torch.stack((cost.detach(), norm))


def agenda(corpus, n):
    turns = read(PROFILE)["schedule"]
    out = []
    for i in range(n):
        epoch = corpus.epoch(i)
        assert len(epoch) == turns[i]["count"] == 3372 and m.digest(epoch) == turns[i]["order"]
        out.extend(epoch)
    assert len(out) == n * 3372
    return out


def measure(arm, plan, material):
    net, opt = start(material.device)
    init = io.signature(net)
    totals = len(plan) * m.PASSES
    hot = []
    for attr in (
        lambda p: p.n,
        lambda p: p.n * p.t * len(p.ids),
        lambda p: p.t * p.k * len(p.ids),
        lambda p: p.n * p.n * len(p.ids),
        lambda p: len(p.ids),
    ):
        hot.append(max(range(len(plan)), key=lambda j: attr(plan[j])))
    all_steps = []
    for i, j in enumerate(hot):
        v = step(net, opt, arm, i + 1, totals, material, plan[j])
        assert torch.isfinite(v).all() and v[1] > 0
        if not i:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        all_steps.append(v.tolist())
    for i in range(8):
        v = step(net, opt, arm, i + 1 + len(hot), totals, material, plan[i])
        assert torch.isfinite(v).all()
    torch.cuda.synchronize()
    t = perf_counter()
    vals = []
    for i, j in enumerate(np.linspace(0, len(plan) - 1, 128, dtype=np.int32).tolist()):
        vals.append(step(net, opt, arm, i + 9 + len(hot), totals, material, plan[j]))
    torch.cuda.synchronize()
    dt = perf_counter() - t
    trial = torch.stack(vals)
    assert torch.isfinite(trial).all() and io.signature(net) != init
    return dict(
        initial=init,
        probes=hot,
        checks=all_steps,
        probe_seconds=dt,
        steps=len(vals),
        step_time=dt / len(vals),
        mean=trial.mean(0).tolist(),
        maximum=trial.max(0).values.tolist(),
    )


def passes(mean_seconds):
    projected = 1.5 * 3372 * max(mean_seconds)
    return dict(seconds_per_epoch=projected, passes=min(m.PASSES, int(4800 / projected)))


def trial():
    _, t = c.setup([TRIAL], cpu=False)
    links = binding()
    d.verify(TRAIN)
    with job(0.77) as run:
        assert run.world == 1
        before = energy(run.gpus)
        corpus = m.Course()
        material = m.Material(corpus, run.device)
        plan = agenda(corpus, 1)
        measures = {}
        for arm in ARMS:
            measures[arm] = measure(arm, plan, material)
            gc.collect()
            torch.cuda.empty_cache()
            print(arm, measures[arm]["step_time"], flush=True)
        a = start(run.device)[0]
        assert len(set([io.signature(a)] + [v["initial"] for v in measures.values()])) == 1
        policy = passes([v["step_time"] for v in measures.values()])
        b = dict(
            bindings=links,
            measures=measures,
            policy=policy,
            entries=m.ENTRIES,
            accepted=policy["passes"] >= 4,
            cost=c.device_cost(t, 5400),
            before=before,
            after=energy(run.gpus),
            unit=os.environ["INVOCATION_ID"],
        )
        write(TRIAL, b)
        print("trial", policy, b["accepted"], sha(TRIAL), flush=True)


def admissible(pin):
    if not pin or sha(TRIAL) != pin:
        raise ValueError("Use the external timing receipt")
    r = read(TRIAL)
    assert r["bindings"] == binding() and r["policy"] == passes(
        [v["step_time"] for v in r["measures"].values()]
    )
    if not r["accepted"] or not 4 <= r["policy"]["passes"] <= m.PASSES:
        raise RuntimeError("No eligible common schedule")
    return r


def config(arm, receipt, trial_pin):
    return dict(
        arm=arm,
        passes=receipt["policy"]["passes"],
        seed=m.SEED,
        initial=receipt["measures"][arm]["initial"],
        trial=trial_pin,
        bindings=receipt["bindings"],
    )


def restore(arm, pin, trial_pin, device="cpu"):
    file, folder = paths(arm)
    card = read(file)
    if not pin or sha(file) != pin or card["job"] != config(arm, admissible(trial_pin), trial_pin):
        raise ValueError("Changed writing condition")
    fn = folder / "weights.safetensors"
    if (
        card["step"] != card["updates"]
        or card["step"] != 3372 * card["job"]["passes"]
        or sha(fn) != card["weights"]
        or card["marks"] != 59966875 * card["job"]["passes"]
    ):
        raise ValueError("Use only the terminal reader")
    net = Composer()
    net.load_state_dict(load_file(fn), strict=True)
    assert io.signature(net) == card["final"]
    return net.to(device).requires_grad_(False).eval()


def fit(arm, trial_pin, cursor=None):
    target, folder = paths(arm)
    if folder.exists() != bool(cursor) or cursor and sha(folder / "cursor.json") != cursor:
        raise FileExistsError(
            "Preserve completed work. Use the exact recovery file for an interruption."
        )
    _, t = c.setup([target], cpu=False)
    trial_info = admissible(trial_pin)
    meta = config(arm, trial_info, trial_pin)
    d.verify(TRAIN)
    with job(0.77) as run:
        assert run.world == 1
        before = energy(run.gpus)
        corpus = m.Course()
        material = m.Material(corpus, run.device)
        plan = agenda(corpus, meta["passes"])
        net, opt = start(run.device)
        assert io.signature(net) == meta["initial"]
        if cursor:
            state = io.resume(folder, net, opt, meta)
        else:
            folder.mkdir(mode=0o700)
            state = dict(step=0, runs=[], job=meta, history=[])
        event = dict(unit=os.environ["INVOCATION_ID"], first=state["step"] + 1, before=before)
        state["runs"].append(event)
        logs = []
        for j in range(state["step"] + 1, len(plan) + 1):
            item = plan[j - 1]
            logs.append(step(net, opt, arm, j, len(plan), material, item))
            if j % 128 == 0 or j == len(plan):
                raw = torch.stack(logs)
                assert torch.isfinite(raw).all()
                record = raw.cpu().numpy()
                work = plan[j - len(logs) : j]
                obs = sum(p.steps for p in work)
                mean = float(sum(p.steps * float(r[0]) for p, r in zip(work, record, strict=True))) / obs
                h = dict(
                    first=state["step"] + 1,
                    last=j,
                    examples=sum(len(p.ids) for p in work),
                    marks=sum(p.marks for p in work),
                    events=obs,
                    mean=mean,
                    max_grad=float(record[:, 1].max()),
                )
                state["history"].append(h)
                state["step"] = j
                event["cost"] = c.device_cost(t, 5400)
                event["after"] = energy(run.gpus)
                assert sum(r["cost"]["wall_seconds"] for r in state["runs"]) < 5400
                print(
                    "fit",
                    arm,
                    j,
                    len(plan),
                    round(mean, 5),
                    round(h["max_grad"], 3),
                    round(event["cost"]["wall_seconds"], 2),
                    flush=True,
                )
                logs = []
                if j % 1024 == 0 or j == len(plan):
                    io.save(folder, net, opt, state)
                    print("recovery", j, sha(folder / "cursor.json"), flush=True)
        totals = {k: sum(row[k] for row in state["history"]) for k in ("marks", "events", "examples")}
        assert totals == {
            k: v * meta["passes"]
            for k, v in dict(marks=59966875, events=1027331, examples=m.DRAWS).items()
        }
        final = io.signature(net)
        assert final != meta["initial"] and all(torch.isfinite(p).all() for p in net.parameters())
        file = folder / "weights.safetensors"
        if file.exists():
            raise FileExistsError(file)
        save_file(io.weights(net), file)
        copy = Composer()
        copy.load_state_dict(load_file(file))
        assert io.signature(copy) == final
        event["cost"] = c.device_cost(t, 5400)
        event["after"] = energy(run.gpus)
        assert sum(r["cost"]["wall_seconds"] for r in state["runs"]) < 5400
        write(
            target,
            dict(
                **state,
                **totals,
                updates=len(plan),
                weights=sha(file),
                bytes=file.stat().st_size,
                final=final,
                cursor=sha(folder / "cursor.json"),
            ),
        )
        restore(arm, sha(target), trial_pin)
        print("terminal", arm, len(plan), sha(target), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    action, *values = sys.argv[1:]
    {"trial": trial, "fit": fit}[action](*values)
