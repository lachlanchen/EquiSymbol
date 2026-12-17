"""Reallocate reading capacity to the six visits to four visual blocks."""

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
from equisymbol import grouped_reading
from research.missing_evidence import mask, grade as evidence, emit as evidence_outputs
from . import learning

PUBLIC = Path("evidence/stream-v1/grouped-reading/")
PRIVATE = Path(".local/stream-v1/grouped-reading/")
TRIAL = PUBLIC / "trial.json"
PROTOCOL = "0bbd9c9980b7673b383fa37b55e7cdd2b16e9b2b806a101bf550886363b5e605"


def paths(arm):
    if arm not in learning.ARMS:
        raise ValueError("Unknown reading fit")
    return PUBLIC / (arm + ".json"), PRIVATE / arm


def bindings(meta, source, outcome):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL or sha(evidence.OUT) != outcome:
        raise ValueError("Use signed training and earlier decision")
    b = reference.bindings(meta, source)
    outcome_record = read(evidence.OUT)
    earlier = evidence_outputs.closed(outcome_record["answers"])
    first = read(evidence.train.TRIAL)
    assert earlier["bindings"]["inputs"][0] == sha(evidence.train.TRIAL)
    assert first["bindings"]["geometry"] == meta and first["bindings"]["parent"] == source
    decision = outcome_record["decision"]
    assert decision["latent"] == decision["comparisons"]["missing/early"]["passes"]
    return dict(
        **b,
        latent=decision["latent"],
        incumbent=decision["reading"],
        prior=outcome,
        grouped=PROTOCOL,
        implementation={
            p: sha(p)
            for p in (
                "equisymbol/grouped_reading.py",
                "research/grouped_reading/train.py",
                "research/grouped_reading/learning.py",
                "research/missing_evidence/mask.py",
                "research/missing_evidence/learning.py",
            )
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


def data(device):
    course, bank = base.prepare(read(geometry.OUT), device)
    pairs = mask.Pairs(course)
    assert pairs.report["pairs"] == 45842 and len(course.rows) == 335002
    return course, bank, pairs


def setup(b, device, arm, report):
    net = shared.restore("shared", b["parent"], b["origin"], device).layer
    assert io.signature(net) == b["initial"]
    system = learning.CourseModel(net, arm, b["latent"])
    opt = system.optimizer()
    spec = options(system, opt)
    return system, opt, dict(**spec, holes=report)


def trial(meta, source, outcome):
    t = perf_counter()
    bounds(20, True)
    if TRIAL.exists():
        raise FileExistsError("Keep original trial")
    b = bindings(meta, source, outcome)
    with job(0.78) as run:
        assert run.world == 1
        start = energy(run.gpus)
        course, bank, pairs = data(run.device)
        measures = {}
        total = 2 * course.length
        boards = course.plans[0]
        biggest = max(range(len(boards)), key=lambda i: boards[i].width * len(boards[i].rows))
        paired = max(range(len(boards)), key=lambda i: boards[i].width * boards[i].pairs)
        probes = {}
        for arm in learning.ARMS:
            system, opt, spec = setup(b, run.device, arm, pairs.report)
            measures[arm] = spec
            original = io.weights(system)
            values = []
            stress = []
            for i in (biggest, paired):
                z = learning.update(system, opt, bank, course[i], pairs[i], 1, total, arm)
                stress.append(learning.report(z, 1))
                active = [v for v in system.parameters() if v.requires_grad]
                if len(stress) == 2:
                    assert all(v.grad is not None for v in active)
                    assert torch.stack([torch.isfinite(v.grad).all() for v in active]).all()
                    if arm == "grouped":
                        changed = [
                            m for m in system.net.modules() if isinstance(m, grouped_reading.Shift)
                        ]
                        assert len(changed) == 16 and all(
                            m.up.abs().sum() > 0 and m.down.grad.abs().sum() > 0 for m in changed
                        )
            assert (stress[-1]["mean_predictor_gradient"] > 0) == b["latent"]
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
            del system, opt, original, active
        assert measures["deletion"]["stationary"] == measures["grouped"]["stationary"]
        allowed = (
            list(learning.ARMS)
            if sum(p["estimate"] for p in probes.values()) <= 1800
            else (["grouped"] if probes["grouped"]["estimate"] <= 1800 else [])
        )
        cost = guard(t)
        assert cost["wall_seconds"] < 1200
        write(
            TRIAL,
            dict(
                bindings=b,
                measure=measures,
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
    rdr = grouped_reading.restore(folder / "weights.safetensors", info["weights"], arm, device)
    assert io.signature(rdr.layer) == info["final"]
    assert learning.stationary(rdr.layer) == trial["measure"][arm]["stationary"]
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
    assert b == bindings(b["geometry"], b["parent"], b["prior"])
    total = trial["total"]
    assert total > 0 and trial["reset"] and trial["seed"] == batches.SEED
    with job(0.78) as run:
        assert run.world == 1
        start = energy(run.gpus)
        course, bank, marks = data(run.device)
        system, opt, spec = setup(b, run.device, arm, marks.report)
        net = system.net
        assert (
            arm in trial["admitted"]
            and spec == trial["measure"][arm]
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
            assert sum(z["cost"]["wall_seconds"] for z in state["runs"]) < 2100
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
        assert any(e["mean_predictor_gradient"] > 0 for e in trace) == b["latent"]
        assert sum(e["positive_alignment"] for e in trace) <= len(course.matches) * 2
        final = io.signature(net)
        assert final != spec["initial"]
        curve = folder / "history.json"
        file = folder / "weights.safetensors"
        write(curve, trace)
        save_file(io.weights(net), str(file))
        digest = sha(file)
        ret = grouped_reading.restore(file, digest, arm, run.device).layer
        assert io.signature(ret) == final and learning.stationary(ret) == spec["stationary"]
        event["after"] = energy(run.gpus)
        event["cost"] = guard(t)
        assert sum(z["cost"]["wall_seconds"] for z in state["runs"]) < 2100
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
