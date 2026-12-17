"""Single-GPU learning, preflight and recovery for the evidence geometry experiment."""

from __future__ import annotations

import gc
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from equisymbol.evidence_reader import EvidenceReader
from research import train_stream_glance as save
from research.glyph_law.inputs import bounds
from research.question_change import paths as d
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_phrases import initialize as init, train as earlier, learning as base

from . import requests, learning as task, reserve as r, geometry

START = "d00e4d0cca5b948a055de42caa6766510fd982c2c75a3ec60c387ab3d3cca053"
CODE = (
    *earlier.CODE,
    "research/evidence_geometry/train.py",
    "research/evidence_geometry/geometry.py",
    "research/evidence_geometry/learning.py",
    "research/evidence_geometry/requests.py",
    "equisymbol/evidence_reader.py",
)
TRIAL = r.PUBLIC / "deep-trial.json"
CHECK = r.PUBLIC / "short-trial.json"


def paths(arm):
    if arm not in task.ARMS:
        raise ValueError("Unknown reader")
    return r.PRIVATE / arm, r.PUBLIC / (arm + ".json")


def binding(plan, deep=None):
    # Only counts, integrity digests and the presence of a separately
    # reserved roster are relevant here. Never open evaluation questions.
    docs = d.read(requests.OUT, plan)
    b = docs["bindings"]
    assert b == requests.binding(b["selection"], b["exposure"])
    d.check(requests.BODIES, docs["bodies"])
    d.check(requests.LEDGER, docs["pages"])
    d.check(r.PUBLIC / "protocol.md", r.DESIGN)
    common = earlier.binding(START)
    canonical = None
    if deep:
        root, file = paths("deep")
        state = d.read(file, deep)
        preflight = d.read(TRIAL, state["job"]["trial"])
        assert preflight["bindings"] == binding(plan)
        d.check(root / "reader.safetensors", state["weights"])
        canonical = state["final"]
    return dict(
        plan=plan,
        deep=deep,
        teacher=canonical,
        original=common,
        hypothesis=r.DESIGN,
        seed=task.SEED,
        mask_seed=task.SEED + 1,
        language=dict(zip(d.NAMES, task.LANGUAGE, strict=True)),
        tuning=task.TUNE,
        additional=task.NEW,
        temperature=geometry.TEMPERATURE,
        distillation=task.DISTILL,
        features=task.IMPROVE,
        paired=task.PAIR,
        code={k: d.digest(k) for k in sorted(set(CODE))},
    )


def prepare(arm, b, device, course):
    torch.manual_seed(task.SEED)
    count = d.read(init.OUT, START)["size"]
    if arm == "deep":
        assert b["deep"] is None
        teacher = None
        initial = init.restore(START, "bound", "cpu")
        net = EvidenceReader(count, 12).inherit(initial)
    else:
        root, file = paths("deep")
        deep = d.read(file, b["deep"])
        teacher = EvidenceReader(count, 12)
        teacher.load_state_dict(load_file(str(d.check(root / "reader.safetensors", deep["weights"]))))
        assert save.signature(teacher) == b["teacher"]
        net = EvidenceReader(count, 4, fade=True).inherit(teacher)
        teacher.eval().requires_grad_(False).to(device)
    start = save.signature(net)
    assert (
        net.training
        and init.digest(net.book.codes) == d.read(init.OUT, START)["controls"]["bound"]["assignment"]
    )
    run = task.Run.create(arm, net.to(device), teacher)
    stamp = dict(
        arm=arm, start=start, data=course.roster, parameters=sum(x.numel() for x in net.parameters())
    )
    return run, stamp


def stream(draw):
    return sha256(draw.get_state().numpy().tobytes()).hexdigest()


def round_trip(run, meta):
    # Include optimizer moments, both random streams, and a real
    # output of the masking generator. Check state equality without
    # relying on deterministic GPU reduction order.
    record = dict(step=1, job=meta, mask=run.draw.get_state())
    before = save.signature(run.model)
    with TemporaryDirectory(dir=r.PRIVATE) as work:
        path = Path(work)
        slip = save.save(path, run.model, run.optimizer, record)

        def sample():
            return (
                torch.rand(8),
                torch.rand(100, device=run.weights.device),
                torch.rand(100, device=run.weights.device, generator=run.draw),
            )

        target = sample()
        # Ensure that a no-op restore would be detected.
        with torch.no_grad():
            next(run.model.parameters()).add_(1)
        opt = run.optimizer
        assert opt.state
        opt.state.clear()
        restored = save.resume(path, run.model, opt, meta)
        run.draw.set_state(restored["mask"])
        assert all(torch.equal(a, b) for a, b in zip(target, sample(), strict=True))
        assert save.signature(run.model) == before == slip["tensors"] and opt.state
        assert all(t["step"].item() >= 1 for t in opt.state.values())
        return dict(
            state=before,
            file=slip["checkpoint"],
            restored=True,
            moments=len(opt.state),
            mask=stream(run.draw),
        )


def numerical(device):
    # A dense enumeration independent of the skewed strip algorithm.
    gen = torch.Generator(device=device).manual_seed(1789)
    t, w = 113, 96
    keys = torch.randn(2, t, 13, device=device, dtype=torch.float64, generator=gen)
    keys = torch.nn.functional.normalize(keys, dim=-1)
    logits = torch.randn(2, t, w, device=device, dtype=torch.float64, generator=gen, requires_grad=True)
    ref = torch.randn(2, t, w, device=device, dtype=torch.float64, generator=gen)
    end = torch.arange(t, device=device)[:, None] + torch.arange(w, device=device)
    invalid = end >= t
    a, b = (x.masked_fill(invalid, -torch.inf).flatten(1) for x in (logits, ref))
    measured = geometry.discrepancy(a, b, keys, w)
    delta = (a.softmax(-1) - b.softmax(-1)).view_as(logits)
    actual = torch.zeros(2, t, t, dtype=logits.dtype, device=device)
    for i in range(t):
        m = min(w, t - i)
        actual[:, i, i : i + m] = delta[:, i, :m]
    k = keys @ keys.transpose(-1, -2)
    # Kernel expectation E[(1+<l,l'>)(1+<r,r'>)]/3.
    dense = (((1 + k) @ actual @ (1 + k)) * actual).sum((1, 2)) / 3
    left = torch.autograd.grad(measured.sum(), logits, retain_graph=True)[0]
    right = torch.autograd.grad(dense.sum(), logits)[0]
    vals = dict(
        values=(measured - dense).abs().max().item(), gradients=(left - right).abs().max().item()
    )
    assert max(vals.values()) < 1e-11 and left.abs().max() > 0
    return vals


def trial(plan, deep=None):
    started = perf_counter()
    bounds(20, True)
    out = CHECK if deep else TRIAL
    if out.exists():
        raise FileExistsError(out)
    b = binding(plan, deep)
    with job(0.8) as worker:
        before = energy(worker.gpus)
        # Tests are independent of all measured pages.
        comparison = numerical(worker.device)
        course = base.Course(START, worker.device)
        n = course.length
        rows = course.plan[:n]

        def volume(i):
            return (len(rows[i].ids) * rows[i].tokens, len(rows[i].ids) * rows[i].width, rows[i].labels)

        long = max(range(n), key=lambda i: (rows[i].tokens, volume(i)))
        wide = max(range(n), key=lambda i: (rows[i].width, volume(i)))
        full = max(range(n), key=volume)
        check = sorted({long, wide, full, *range(32)})
        checks = {}
        for arm in task.STUDENTS if deep else ("deep",):
            run, meta = prepare(arm, b, worker.device, course)
            start = stream(run.draw)
            for i in (full, long):
                run.step(course, i)
            replay = round_trip(run, meta)
            assert replay["state"] != meta["start"]
            torch.cuda.synchronize()
            counts = []
            rates = []
            for epoch in (0, 1):
                mark = perf_counter()
                result = sum(run.step(course, epoch * n + i) for i in check)
                counts.append(task.totals(result, len(check)))
                torch.cuda.synchronize()
                rates.append((perf_counter() - mark) / len(check))
            estimate = (rates[0] + 2 * rates[1]) * n
            if deep:
                assert save.signature(run.teacher) == b["teacher"] and all(
                    r["covered_marks"] > 0 for r in counts
                )
                assert all(r["divergence"] > 0 for r in counts)
                if arm != "posterior":
                    assert all(r["distance"] > 0 for r in counts)
            del run
            gc.collect()
            torch.cuda.empty_cache()
            reset, second = prepare(arm, b, worker.device, course)
            assert meta == second and stream(reset.draw) == start and not reset.optimizer.state
            del reset
            gc.collect()
            torch.cuda.empty_cache()
            checks[arm] = dict(
                job=meta,
                restoration=replay,
                per_step=rates,
                summary=counts,
                expected_seconds=estimate,
                reset=True,
            )
            print("checked", arm, estimate, flush=True)
        cost = init.guard(started)
        ok = max(x["expected_seconds"] for x in checks.values()) < 6600
        d.save(
            out,
            dict(
                bindings=b,
                checks=checks,
                numerical=comparison,
                sample=check,
                additional=[full, long],
                admitted=ok and cost["allocated"] < 20 * 2**30,
                before=before,
                after=energy(worker.gpus),
                cost=cost,
            ),
        )
        print(out, d.digest(out), flush=True)


def export(model, file):
    state = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if not k.startswith("extra.")
    }
    check = EvidenceReader(len(model.book.codes), depth=len(model.layers)).eval().requires_grad_(False)
    if file.exists():
        raise FileExistsError(file)
    save_file(state, str(file))
    check.load_state_dict(load_file(str(file)))
    assert all(torch.equal(state[k], v) for k, v in check.state_dict().items())
    assert check.inventory()["floating"] == sum(v.numel() for v in check.parameters())
    return check


def summarize(course, history, arm):
    rows = earlier.summarize(course, history)
    for i, row in enumerate(rows):
        for field in task.METRICS[len(base.FIELDS) :]:
            row[field] = sum(
                y[field] for y in history if i * course.length < y["end"] <= (i + 1) * course.length
            )
        assert row["double_weight"] == 9608 + 20537 + 14186
        assert (arm == "deep") == (row["covered_marks"] == 0)
        assert (arm in ("deep", "posterior")) == (row["distance"] == 0)
    return rows


def fit(arm, trial, cursor=None):
    started = perf_counter()
    bounds(20, True)
    root, out = paths(arm)
    if out.exists() or root.exists() != bool(cursor):
        raise FileExistsError("Preserve earlier training")
    record = d.read(TRIAL if arm == "deep" else CHECK, trial)
    b = record["bindings"]
    pin = START
    assert record["admitted"] and binding(b["plan"], b["deep"]) == b
    with job(0.8) as run:
        before = energy(run.gpus)
        course = base.Course(pin, run.device)
        total = len(course.plan)
        learner, j = prepare(arm, b, run.device, course)
        model = learner.model
        opt = learner.optimizer
        assert j == record["checks"][arm]["job"]
        meta = dict(trial=trial, **j)
        if cursor:
            d.check(root / "cursor.json", cursor)
            state = save.resume(root, model, opt, meta)
            learner.draw.set_state(state["mask"])
        else:
            root.mkdir()
            state = dict(job=meta, step=0, runs=[], history=[])
        live = dict(
            invocation=os.environ["INVOCATION_ID"], before=before, cursor=cursor, start=state["step"]
        )
        state["runs"].append(live)
        last = perf_counter()
        acc = 0
        for i in range(state["step"], total):
            acc = acc + learner.step(course, i)
            n = i + 1
            if n % 128 and n % course.length:
                continue
            metrics = task.totals(acc, n - state["step"])
            acc = 0
            live["cost"] = init.guard(started)
            assert sum(t["cost"]["wall_seconds"] for t in state["runs"]) < 7200
            now = perf_counter()
            line = dict(begin=state["step"] + 1, end=n, seconds=now - last, **metrics)
            state["step"] = n
            state["history"].append(line)
            print(
                "learn",
                arm,
                n,
                total,
                round(metrics["nll"] / metrics["questions"], 5),
                round(metrics["located"] / metrics["questions"], 5),
                round(metrics["alpha"], 5),
                round(now - started, 3),
                live["cost"]["allocated"],
                flush=True,
            )
            if n % earlier.EVERY == 0 or n % course.length == 0:
                state["mask"] = learner.draw.get_state()
                save.save(root, model, opt, state)
                print("cursor", n, d.digest(root / "cursor.json"), flush=True)
            last = perf_counter()
        trials = summarize(course, state["history"], arm)
        if learner.teacher is not None:
            assert save.signature(learner.teacher) == b["teacher"]
        weights = root / "reader.safetensors"
        frozen = export(model, weights)
        model.eval().requires_grad_(False)
        with torch.no_grad():
            # One-core float32 replay avoids atomic summation order in the GPU scatter.
            # Both encoders receive the identical final training batch.
            field = course[total - 1][0]
            sample = type(field)(*(x.cpu() for x in field))
            replay = frozen.cpu()(sample)
            assert torch.equal(replay, model.cpu()(sample))
            assert torch.isfinite(replay.max(dim=1).values).all()
        assert (
            init.digest(frozen.book.codes.cpu())
            == d.read(init.OUT, pin)["controls"]["bound"]["assignment"]
        )
        log = root / "history.json"
        d.save(log, state["history"])
        result = dict(
            job=meta,
            runs=state["runs"],
            traversals=trials,
            steps=total,
            inventory=frozen.inventory(),
            weights=d.digest(weights),
            bytes=weights.stat().st_size,
            final=save.signature(frozen),
            export_check=dict(rows=len(replay), precision="cpu-float32", logits_equal=True),
            history=d.digest(log),
            cursor=d.digest(root / "cursor.json"),
            mask_state=stream(learner.draw),
        )
        live["after"] = energy(run.gpus)
        live["cost"] = init.guard(started)
        assert sum(t["cost"]["wall_seconds"] for t in state["runs"]) < 7200
        d.save(out, result)
        print("sealed", out, d.digest(out), flush=True)


if __name__ == "__main__":
    kind, *args = sys.argv[1:]
    if kind == "trial":
        trial(*args)
    else:
        fit(kind, *args)
