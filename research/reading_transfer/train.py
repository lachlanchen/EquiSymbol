"""Compare one question continuation with and without assignment supervision."""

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
from . import archives, geometry, learning, batches

TRIAL = archives.PUBLIC / "trial.json"
FILES = tuple(
    sorted(
        set(
            [
                *shared.FILES,
                "research/reading_transfer/train.py",
                "research/reading_transfer/interaction.py",
                "research/reading_transfer/learning.py",
            ]
        )
    )
)


def paths(arm):
    if arm not in learning.ARMS:
        raise ValueError(arm)
    return archives.PUBLIC / (arm + ".json"), archives.PRIVATE / arm


def bindings(meta, source):
    plan = geometry.verify(meta)
    origin = shared.paths("shared")[0]
    if sha(origin) != source:
        raise ValueError("Expected the full Shared fit")
    state = read(origin)
    return dict(
        protocol=geometry.RULE,
        geometry=meta,
        orders=plan["schedules"],
        parent=source,
        origin=state["job"]["trial"],
        initial=state["final"],
        weights=state["weights"],
        code={f: sha(f) for f in FILES},
    )


def options(model, opt):
    return dict(
        active=sum(v.numel() for p in opt.param_groups for v in p["params"]),
        inventory=model.inventory(),
        stored=model.size(),
        stationary=learning.backbone(model),
        initial=io.signature(model),
    )


def setup(b, device):
    info = read(geometry.OUT)
    course, bank = learning.prepare(info, device)
    model = shared.restore("shared", b["parent"], b["origin"], device).layer
    optimizer = learning.configure(model)
    spec = options(model, optimizer)
    assert spec["initial"] == b["initial"]
    return course, bank, model, optimizer, spec


def budget(steps, times):
    estimated = max(median(times), sum(times) / len(times)) * steps
    n = 2 if estimated * 2 <= 4500 else int(estimated <= 4500)
    return dict(per_traversal=estimated, traversals=n, total=steps * n)


def trial(meta, source):
    t = perf_counter()
    bounds(20, True)
    if TRIAL.exists():
        raise FileExistsError("Keep the original timing and checks")
    b = bindings(meta, source)
    with job(0.78) as run:
        assert run.world == 1
        before = energy(run.gpus)
        course, bank, net, opt, spec = setup(b, run.device)
        initial = io.weights(net)
        total = 2 * course.length
        longest = max(
            range(course.length), key=lambda j: course.plans[0][j].width * len(course.plans[0][j].rows)
        )
        check = learning.update(net, opt, bank, course[longest], 1, total, "interaction")
        assert torch.isfinite(check).all()
        assert learning.backbone(net) == spec["stationary"] and io.signature(net) != spec["initial"]
        times = []
        counter = 0
        torch.cuda.synchronize()
        for i in range(136):
            t0 = perf_counter()
            sample = course[i]
            stats = learning.update(net, opt, bank, sample, 2 + i, total, "interaction")
            torch.cuda.synchronize()
            if i >= 8:
                times.append(perf_counter() - t0)
                counter = counter + stats
        assert torch.isfinite(counter).all() and len(times) == 128
        result = budget(course.length, times)
        net.load_state_dict(initial, strict=True)
        opt = learning.configure(net)
        assert spec == options(net, opt) and not len(opt.state)
        cost = guard(t)
        assert cost["wall_seconds"] < 3600
        write(
            TRIAL,
            dict(
                bindings=b,
                measure=spec,
                max_request=longest,
                longest=learning.report(check, 1),
                timing=times,
                training=learning.report(counter, 128),
                reset=True,
                seed=batches.SEED,
                **result,
                board=[before, energy(run.gpus)],
                cost=cost,
            ),
        )
        print("trial", sha(TRIAL), result, flush=True)
        if result["total"] == 0:
            raise RuntimeError("A traversal would exceed the allotted time")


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
    assert learning.backbone(rdr.layer) == trial["measure"]["stationary"]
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
        course, bank, net, opt, spec = setup(b, run.device)
        assert spec == trial["measure"] and total == course.length * trial["traversals"]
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
            state = io.resume(folder, net, opt, meta)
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
            accumulator = accumulator + learning.update(net, opt, bank, course[i], step, total, arm)
            if step % 128 and step % course.length:
                continue
            count = step - state["step"]
            report = learning.report(accumulator, count)
            cost = guard(t)
            assert cost["wall_seconds"] < 6000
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
                round(now - t, 1),
                cost["allocated"],
                flush=True,
            )
            if step % 1024 == 0 or step % course.length == 0:
                io.save(folder, net, opt, state)
            last = perf_counter()
            accumulator = 0
        trace = state["history"]
        assert state["step"] == total == trace[-1]["last"] and trace[0]["first"] == 1
        assert all(a["last"] + 1 == d["first"] for a, d in zip(trace, trace[1:]))
        assert sum(r["queries"] for r in trace) == len(course.rows) * trial["traversals"]
        assert sum(r["pairs"] for r in trace) == len(course.matches) * trial["traversals"]
        assert learning.backbone(net) == spec["stationary"]
        final = io.signature(net)
        assert final != spec["initial"]
        curve = folder / "history.json"
        file = folder / "weights.safetensors"
        write(curve, trace)
        save_file(io.weights(net), str(file))
        digest = sha(file)
        ret = shared.Reader.load(file, arm="shared", checksum=digest, device=run.device).layer
        assert io.signature(ret) == final and learning.backbone(ret) == spec["stationary"]
        event["after"] = energy(run.gpus)
        event["cost"] = guard(t)
        assert event["cost"]["wall_seconds"] < 6000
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
