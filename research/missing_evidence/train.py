"""Train the latent evidence predictor, then remove it for entirely ordinary reading."""

from __future__ import annotations

from statistics import median
from time import perf_counter
import sys
import os

from safetensors.torch import save_file
import torch
from research.glyph_context import train as shared
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.stream_legend import read, sha, write
from research import train_stream_glance as io
from research.answer_prediction.train import guard
from research.glyph_law.inputs import bounds
from pathlib import Path
from research.reading_transfer import train as reference, geometry, batches, learning as base
from . import learning, mask

PUBLIC = Path("evidence/stream-v1/missing-evidence/")
PRIVATE = Path(".local/stream-v1/missing-evidence/")
TRIAL = PUBLIC / "trial.json"
PROTOCOL = "4f146d7a13bb3e543786c89ee1e380fa67364d6ff3e0fb56315170630d8d576a"


def paths(arm):
    if arm not in learning.ARMS:
        raise ValueError("Unknown reading fit")
    return PUBLIC / (arm + ".json"), PRIVATE / arm


def bindings(meta, source):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL:
        raise ValueError("Changed protocol")
    b = reference.bindings(meta, source)
    return dict(
        **b,
        missing=PROTOCOL,
        projection={
            str(p): sha(p)
            for p in sorted(Path("research/missing_evidence/").glob("*.py"))
            if p.name in {"train.py", "learning.py", "mask.py", "__init__.py"}
        },
    )


def options(system, opt):
    net = system.net
    return dict(
        active=sum(p.numel() for p in net.parameters() if p.requires_grad),
        learning=sum(p.numel() for p in opt.param_groups[0]["params"]),
        inventory=net.inventory(),
        stored=net.size(),
        stationary=learning.stationary(net),
        initial=io.signature(net),
        train_initial=io.signature(system),
    )


def setup(b, device):
    course, bank = base.prepare(read(geometry.OUT), device)
    pairs = mask.Pairs(course)
    assert pairs.report["pairs"] == 45842 and len(course.rows) == 335002
    net = shared.restore("shared", b["parent"], b["origin"], device).layer
    system = learning.CourseModel(net)
    opt = system.optimizer()
    spec = options(system, opt)
    assert spec["initial"] == b["initial"]
    return course, bank, pairs, system, opt, dict(**spec, holes=pairs.report)


def trial(meta, source):
    t = perf_counter()
    bounds(20, True)
    if TRIAL.exists():
        raise FileExistsError("Keep original trial")
    b = bindings(meta, source)
    with job(0.78) as run:
        assert run.world == 1
        start = energy(run.gpus)
        course, bank, pairs, system, opt, spec = setup(b, run.device)
        original = io.weights(system)
        total = 2 * course.length
        boards = course.plans[0]
        biggest = max(range(len(boards)), key=lambda i: boards[i].width * len(boards[i].rows))
        paired = max(range(len(boards)), key=lambda i: boards[i].width * boards[i].pairs)
        probes = {}
        for arm in learning.ARMS:
            values = []
            stress = []
            for i in (biggest, paired):
                z = learning.update(system, opt, bank, course[i], pairs[i], 1, total, arm)
                stress.append(learning.report(z, 1))
            assert (stress[-1]["mean_predictor_gradient"] > 0) == (arm == "missing")
            assert learning.stationary(system.net) == spec["stationary"]
            assert io.signature(system.net) != spec["initial"]
            acc = 0
            torch.cuda.synchronize()
            for i in range(136):
                j = int(i * course.length / 136)
                now = perf_counter()
                z = learning.update(system, opt, bank, course[j], pairs[j], i + 1, total, arm)
                torch.cuda.synchronize()
                if i >= 8:
                    values.append(perf_counter() - now)
                    acc = acc + z
            assert torch.isfinite(acc).all() and len(values) == 128
            estimate = max(median(values), sum(values) / len(values)) * total
            probes[arm] = dict(
                times=values, estimate=estimate, stress=stress, training=learning.report(acc, 128)
            )
            print("estimated", arm, estimate, flush=True)
            system.load_state_dict(original, strict=True)
            opt = system.optimizer()
            assert dict(**options(system, opt), holes=pairs.report) == spec and not opt.state
        allowed = all(x["estimate"] <= 2400 for x in probes.values())
        cost = guard(t)
        assert cost["wall_seconds"] < 1800
        write(
            TRIAL,
            dict(
                bindings=b,
                measure=spec,
                reset=True,
                seed=batches.SEED,
                probes=probes,
                longest=biggest,
                paired=paired,
                total=total,
                traversals=2,
                admitted=allowed,
                board=[start, energy(run.gpus)],
                cost=cost,
            ),
        )
        print("trial", sha(TRIAL), allowed, flush=True)
        if not allowed:
            raise RuntimeError("Two passes would exceed the registered limit")


def restore(arm, pin, device="cpu"):
    out, folder = paths(arm)
    if not __debug__ or sha(out) != pin:
        raise ValueError("Unknown continuation")
    info = read(out)
    assert info["job"]["arm"] == arm and info["job"]["trial"] == sha(TRIAL)
    trial = read(TRIAL)
    assert info["step"] == trial["total"] and info["step"] > 0
    rdr = shared.Reader.load(
        folder / "weights.safetensors", arm="shared", checksum=info["weights"], device=device
    )
    assert io.signature(rdr.layer) == info["final"]
    assert learning.stationary(rdr.layer) == trial["measure"]["stationary"]
    return rdr


def fit(pin, arm, cursor=None):
    t = perf_counter()
    bounds(20, True)
    if sha(TRIAL) != pin:
        raise ValueError("Unknown trial")
    out, folder = paths(arm)
    if out.exists() or folder.exists() != bool(cursor):
        raise FileExistsError("Keep the existing fit")
    trial = read(TRIAL)
    b = trial["bindings"]
    assert b == bindings(b["geometry"], b["parent"])
    total = trial["total"]
    assert total > 0 and trial["reset"] and trial["seed"] == batches.SEED
    with job(0.78) as run:
        assert run.world == 1
        start = energy(run.gpus)
        course, bank, marks, system, opt, spec = setup(b, run.device)
        net = system.net
        assert (
            trial["admitted"]
            and spec == trial["measure"]
            and total == course.length * trial["traversals"]
        )
        meta = dict(
            arm=arm,
            seed=batches.SEED,
            trial=pin,
            orders=b["orders"],
            schedule=total,
            torch=str(torch.__version__),
            **spec,
        )
        if cursor:
            if sha(folder / "cursor.json") != cursor:
                raise ValueError("Unauthenticated restart")
            state = io.resume(folder, system, opt, meta)
        else:
            folder.mkdir(parents=True)
            state = dict(job=meta, step=0, runs=[], history=[])
        event = dict(
            invocation=os.environ["INVOCATION_ID"], start=state["step"], cursor=cursor, before=start
        )
        state["runs"].append(event)
        last = perf_counter()
        accumulator = 0
        for i in range(state["step"], total):
            step = i + 1
            accumulator = accumulator + learning.update(
                system, opt, bank, course[i], marks[i], step, total, arm
            )
            if step % 128 and step % course.length:
                continue
            count = step - state["step"]
            report = learning.report(accumulator, count)
            cost = guard(t)
            event["cost"] = cost
            assert sum(z["cost"]["wall_seconds"] for z in state["runs"]) < 3000
            now = perf_counter()
            record = dict(first=state["step"] + 1, last=step, seconds=now - last, **report)
            state["history"].append(record)
            state["step"] = step
            print(
                arm,
                step,
                total,
                round(report["nll"], 4),
                round(report["assignment"], 4),
                round(report["exact"] / report["queries"], 4),
                round(report["mean_alignment"], 4),
                round(now - t, 1),
                cost["allocated"],
                flush=True,
            )
            if step % 1024 == 0 or step % course.length == 0:
                io.save(folder, system, opt, state)
            last = perf_counter()
            accumulator = 0
        trace = state["history"]
        assert state["step"] == total == trace[-1]["last"] and trace[0]["first"] == 1
        assert all(a["last"] + 1 == d["first"] for a, d in zip(trace, trace[1:]))
        assert sum(r["queries"] for r in trace) == len(course.rows) * trial["traversals"]
        assert sum(r["pairs"] for r in trace) == len(course.matches) * trial["traversals"]
        assert learning.stationary(net) == spec["stationary"]
        assert any(e["mean_predictor_gradient"] > 0 for e in trace) == (arm == "missing")
        assert sum(e["positive_alignment"] for e in trace) <= len(course.matches) * 2
        final = io.signature(net)
        assert final != spec["initial"]
        curve = folder / "history.json"
        file = folder / "weights.safetensors"
        write(curve, trace)
        save_file(io.weights(net), str(file))
        digest = sha(file)
        ret = shared.Reader.load(file, arm="shared", checksum=digest, device=run.device).layer
        assert io.signature(ret) == final and learning.stationary(ret) == spec["stationary"]
        event["after"] = energy(run.gpus)
        event["cost"] = guard(t)
        assert sum(z["cost"]["wall_seconds"] for z in state["runs"]) < 3000
        write(
            out,
            dict(
                job=meta,
                runs=state["runs"],
                step=total,
                final=final,
                origin=b["weights"],
                history=sha(curve),
                weights=digest,
                trained=io.signature(system),
                bytes=file.stat().st_size,
                queries=sum(r["queries"] for r in trace),
                pairs=sum(r["pairs"] for r in trace),
                cursor=sha(folder / "cursor.json"),
                last=trace[-1],
            ),
        )
        print("fit", sha(out), digest, flush=True)


if __name__ == "__main__":
    {"trial": trial, "fit": fit}[sys.argv[1]](*sys.argv[2:])
