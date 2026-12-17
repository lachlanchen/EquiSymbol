"""Compare three training objectives with identical visible inputs and deployed size."""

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
from research.reading_transfer import geometry, batches, learning as base
from equisymbol import grouped_reading
from research.grouped_reading import train as control
from . import paths as d, student as learning, teacher

PUBLIC = d.OUT
PRIVATE = d.HOME
TRIAL = PUBLIC / "trial.json"
STUDY = "8d443bbf9db5d5a5b5ce56e0d7572f3cd16ccc66da75cb6af47cecf91dfb2468"
REFERENCES = {
    "trial.json": "5a228e5fbdad6180feb44652d866fe820a20c2d6bad40eba8cad2e56989210d6",
    "grouped.json": "fe5af128d154da29784edd4ddcb840c1c6446f2587823cd3252d1d82495793d2",
    "result.json": "ed9af676e084ea1b8ecea1aa951fcc05596da94b3f63457cacce3f902233ce6d",
}


def paths(arm):
    if arm not in learning.ARMS:
        raise ValueError("Unexpected continuation")
    return PUBLIC / (arm + ".json"), PRIVATE / arm


def bindings(signals, study):
    if not __debug__ or study != STUDY or sha(PUBLIC / "student.md") != study:
        raise ValueError("Require student design")
    d.check(PUBLIC / "protocol.md", d.PROTOCOL)
    s = d.read(teacher.PUBLIC, signals)
    if not s["score"]["qualified"] or s["code"] != d.source(*teacher.FILES) or s["plan"] != d.PLAN:
        raise ValueError("Instructor qualification failed")
    earlier, initial, decision = (d.read(control.PUBLIC / k, v) for k, v in REFERENCES.items())
    b = earlier["bindings"]
    if (
        b != control.bindings(b["geometry"], b["parent"], b["prior"])
        or b["latent"]
        or b["geometry"] != d.PLAN
        or earlier["seed"] != batches.SEED
        or earlier["total"] != 20954
        or initial["job"]["trial"] != REFERENCES["trial.json"]
        or initial["job"]["orders"] != b["orders"]
    ):
        raise ValueError("Cannot reproduce the matched control")
    assert earlier["measure"]["grouped"]["initial"] == initial["job"]["initial"]
    assert initial["step"] == 20954 and initial["pairs"] == 91684 and initial["queries"] == 670004
    assert sha(control.PRIVATE / "grouped" / "weights.safetensors") == initial["weights"]
    return dict(
        **b,
        study=study,
        signals=signals,
        unassisted=REFERENCES,
        original_input=initial["job"]["initial"],
        previous=decision["decision"]["reading"],
        code_student=d.source("student.py", "train.py", *teacher.FILES),
    )


def options(system, opt):
    return control.options(system, opt)


def data(device, b):
    course, bank = base.prepare(read(geometry.OUT), device)
    assert len(course.rows) == d.COUNT and len(course.matches) == d.PAIRS and 2 * course.length == 20954
    return course, bank, learning.Signals(course, b["signals"])


def setup(b, device, arm, report):
    net = shared.restore("shared", b["parent"], b["origin"], device).layer
    assert io.signature(net) == b["initial"]
    system = learning.Student(net, arm)
    opt = system.optimizer()
    spec = options(system, opt)
    reference = read(control.PUBLIC / "grouped.json")["job"]
    assert all(
        spec[k] == reference[k] for k in ("initial", "active", "stationary", "inventory", "stored")
    )
    assert spec["initial"] == b["original_input"] and spec["active"] == 1339874
    return system, opt, dict(**spec, signals=report)


def trial(signals, study):
    t = perf_counter()
    bounds(20, True)
    if TRIAL.exists():
        raise FileExistsError("Keep original trial")
    b = bindings(signals, study)
    with job(0.78) as run:
        assert run.world == 1
        start = energy(run.gpus)
        course, bank, pairs = data(run.device, b)
        measures = {}
        total = 2 * course.length
        boards = course.plans[0]
        biggest = max(range(len(boards)), key=lambda i: boards[i].width * len(boards[i].rows))
        paired = max(range(len(boards)), key=lambda i: boards[i].width * boards[i].pairs)
        probes = {}
        for arm in learning.ARMS:
            system, opt, spec = setup(b, run.device, arm, pairs.info)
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
                    if arm in learning.ARMS:
                        changed = [
                            m for m in system.net.modules() if isinstance(m, grouped_reading.Shift)
                        ]
                        assert len(changed) == 16 and all(
                            m.up.abs().sum() > 0 and m.down.grad.abs().sum() > 0 for m in changed
                        )
            assert (stress[-1]["mean_predictor_gradient"] > 0) == (arm == "change")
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
            assert dict(**options(system, opt), signals=pairs.info) == spec and not opt.state
            del system, opt, original, active
        assert len({row["initial"] for row in measures.values()}) == 1
        allowed = list(learning.ARMS) if max(p["estimate"] for p in probes.values()) < 1800 else []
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
    assert b == bindings(b["signals"], b["study"])
    total = trial["total"]
    assert total > 0 and trial["reset"] and trial["seed"] == batches.SEED
    with job(0.78) as run:
        assert run.world == 1
        start = energy(run.gpus)
        course, bank, marks = data(run.device, b)
        system, opt, spec = setup(b, run.device, arm, marks.info)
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
        assert any(e["mean_predictor_gradient"] > 0 for e in trace) == (arm == "change")
        assert sum(e["positive_alignment"] for e in trace) <= len(course.matches) * 2
        if arm == "full":
            assert sum(e["guided"] for e in trace) == 2 * marks.info["total"]
        if arm == "change":
            assert sum(e["active_pairs"] for e in trace) == 2 * marks.info["pairs"]
        final = io.signature(net)
        assert final != spec["initial"]
        curve = folder / "history.json"
        file = folder / "weights.safetensors"
        write(curve, trace)
        save_file(io.weights(net), str(file))
        digest = sha(file)
        ret = grouped_reading.restore(file, digest, "grouped", run.device).layer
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
