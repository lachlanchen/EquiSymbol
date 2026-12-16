"""Train the answer predictor on the complete authenticated visual QA course."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file

from equisymbol.answer_prediction import MODES, Reader
from radial.stream_glance_reader import Reader as Camera
from research import train_ilm_prediction as earlier
from research.glyph_law.inputs import bounds
from research.stream_foreign_features import resources
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import learning as task


PUBLIC = Path("evidence/stream-v1/answer-prediction")
PRIVATE = Path(".local/stream-v1/answer-prediction")
PROTOCOL = "1641ee8564a180e1cbee80adbf4e6d643b74f9206247883abdb84b8aeefe73a2"
TRIAL = PUBLIC / "trial.json"
FILES = sorted(
    set(
        [
            *earlier.FILES,
            "equisymbol/answer_prediction.py",
            "research/answer_prediction/learning.py",
            "research/answer_prediction/train.py",
            "research/train_ilm_prediction.py",
            "research/train_stream_glance.py",
            "research/train_stream_corpus.py",
            "research/stream_runtime.py",
            "research/glyph_law/inputs.py",
            "radial/stream_thumbnail.py",
            "radial/stream_folio.py",
            "radial/stream_attention_transfer.py",
            "radial/stream_selection_input.py",
            "research/stream_legend.py",
        ]
    )
)
COURSE = earlier.earlier
IO = earlier.tools
COUNT = 386_084


def signature():
    if not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL or sha(COURSE.REG) != earlier.COURSE:
        raise ValueError("The registered experiment or training schedule changed")
    old = read(COURSE.REG)
    assert old == COURSE.manifest(old["compiled"])
    fit = IO.document("find", "shift", earlier.PARENT, old["earlier"], sha(IO.ADMISSION))
    assert old["total"]["steps"] == 14830 and old["total"]["presentations"] == 472448
    return dict(
        protocol=PROTOCOL,
        code={str(k): sha(k) for k in FILES},
        course=earlier.COURSE,
        total=old["total"],
        parent=earlier.PARENT,
        source=fit["final"],
        prior_weights=fit["weights"],
        modes=list(MODES),
        seed=task.SEED,
        rate=task.RATE,
        ema=task.DECAY,
        scale=task.SCALE,
        factor=task.FACTOR,
        block=task.BLOCK,
    )


def paths(mode):
    if mode not in MODES:
        raise ValueError("Unknown learning condition")
    return PUBLIC / f"{mode}.json", PRIVATE / mode


def admit(pin, production):
    if production and sha(TRIAL) != pin or not production and pin != PROTOCOL:
        raise ValueError("Require external signature")
    record = signature()
    if production:
        trial = read(TRIAL)
        assert record == trial["bindings"] and trial["reset"]
    return record


def initialize(device, record):
    parent = Camera.load("shift", earlier.PARENT).layer
    assert IO.signature(parent) == record["source"]
    net, opt = task.prepare(device, parent.field.eye.state_dict())
    assert IO.signature(parent.field.eye) == IO.signature(net.model.local.eye)
    assert IO.signature(net.teacher) == IO.signature(net.model.local)
    assert net.model.size() == COUNT <= 405661
    assert all(p.requires_grad for p in net.model.parameters())
    assert not any(p.requires_grad for p in net.teacher.parameters())
    return net, opt


def guard(start):
    x = resources(start)
    if (
        x["allocated"] > 19 * 2**30
        or x["swap"]
        or x["wall_seconds"] >= 9000
        or x["cgroup_peak"] > 20 * 2**30
    ):
        raise RuntimeError("Answer learning resource limit")
    return x


def course(device):
    return COURSE.prepare(read(COURSE.plan.REPORT), device)


def describe(totals, steps):
    (
        main,
        n,
        hits,
        nll,
        penalty,
        pairs,
        agree,
        both,
        extra,
        boundaries,
        gaps,
        var,
        local,
        hidden,
        sites,
        norm,
        total,
    ) = totals.tolist()
    return dict(
        examples=int(n),
        pairs=int(pairs),
        correct=int(hits),
        same=int(agree),
        both=int(both),
        covered=int(hidden),
        sites=int(sites),
        nll=nll / n,
        correct_rate=hits / n,
        agreement_loss=penalty / max(1, pairs),
        supervised=main / steps,
        boundary_correct=int(boundaries),
        boundary_margin=gaps / (2 * n),
        visual_loss=extra / (2 * n),
        predictor_variance=var / (2 * n),
        target_variance=local / (2 * n),
        grad_norm=norm / steps,
        objective=total / steps,
    )


def trial(pin):
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    start = perf_counter()
    bounds(20, True)
    bindings = admit(pin, False)
    with job(0.78) as run:
        assert run.world == 1
        data = course(run.device)
        net, opt = initialize(run.device, bindings)
        initial = IO.signature(net)
        camera = IO.signature(net.model.local.eye)
        plan = data[0]
        longest = {}
        for j, (group, n, _, ids) in enumerate(plan, 1):
            measure = int(n) * (64 + len(ids))
            if group not in longest or measure > longest[group][0]:
                longest[group] = measure, j, int(n)
        geometry = []
        for step, (group, (_, i, n)) in enumerate(longest.items(), 1):
            batch = earlier.data(data, i)
            assert batch[0].source.shape[1] == n
            stats = task.update(net, opt, batch, "displaced", step, 2 * len(plan))
            geometry.append(dict(source=group, i=i, width=n, rows=len(batch[2]), loss=float(stats[-1])))
        for i in range(1, 17):
            task.update(net, opt, earlier.data(data, i), MODES[i % 3], i, 2 * len(plan))
        # Uniformly spaced course batches include all three collections and both layout modes.
        sample = [1 + (i * len(plan)) // 128 for i in range(128)]
        torch.cuda.synchronize()
        stamp = perf_counter()
        total = 0
        for j, i in enumerate(sample, 17):
            total = total + task.update(net, opt, earlier.data(data, i), "predict", j, 2 * len(plan))
        torch.cuda.synchronize()
        clock = perf_counter() - stamp
        estimate = clock / 128 * 2 * len(plan) * len(MODES)
        assert initial != IO.signature(net)
        out = describe(total, 128)
        del net, opt
        gc.collect()
        other, _ = initialize(run.device, bindings)
        assert IO.signature(other) == initial
        record = dict(
            bindings=bindings,
            initial=initial,
            eye=camera,
            reset=True,
            weights=other.model.size(),
            teacher=sum(p.numel() for p in other.teacher.parameters()),
            longest=geometry,
            indices=sample,
            timing=clock,
            diagnostic=out,
            projected_seconds=estimate,
            traversals=2 if estimate <= 14400 else 1,
            unit=os.environ["INVOCATION_ID"],
            cost=guard(start),
        )
        write(TRIAL, record)
        print("Trial", clock, estimate, record["traversals"], sha(TRIAL), flush=True)


def restore(mode, pin, auth, device="cpu"):
    dest, folder = paths(mode)
    if sha(dest) != pin or sha(TRIAL) != auth:
        raise ValueError("Unpinned release")
    checkpoint = read(dest)
    trial = read(TRIAL)
    assert checkpoint["job"]["mode"] == mode and checkpoint["job"]["trial"] == auth
    assert checkpoint["step"] == checkpoint["job"]["steps"] == 14830 * trial["traversals"]
    assert checkpoint["examples"] == 472448 * trial["traversals"]
    assert checkpoint["parameters"] == trial["weights"] == COUNT
    assert all(sha(k) == v for k, v in trial["bindings"]["code"].items())
    file = folder / "weights.safetensors"
    assert str(file) == checkpoint["file"] and sha(folder / "history.json") == checkpoint["history"]
    reader = Reader.load(file, checksum=checkpoint["weights"], arm=mode, device=device)
    assert IO.signature(reader.layer) == checkpoint["final"]
    return reader


def fit(pin, mode, cursor=None):
    start = perf_counter()
    bounds(20, True)
    dest, folder = paths(mode)
    if dest.exists() or folder.exists() != bool(cursor):
        raise FileExistsError("New training folder or explicit recovery cursor required")
    bindings = admit(pin, True)
    trial = read(TRIAL)
    steps = 14830 * trial["traversals"]
    meta = dict(
        trial=pin,
        mode=mode,
        seed=task.SEED,
        initial=trial["initial"],
        steps=steps,
        torch=str(torch.__version__),
    )
    with job(0.78) as run:
        assert run.world == 1
        before = energy(run.gpus)
        sources = course(run.device)
        net, opt = initialize(run.device, bindings)
        assert IO.signature(net) == trial["initial"]
        if cursor:
            if sha(folder / "cursor.json") != cursor:
                raise ValueError("Invalid recovery checksum")
            state = IO.resume(folder, net, opt, meta)
        else:
            folder.mkdir(parents=True)
            state = dict(step=0, job=meta, history=[], runs=[])
        session = dict(
            device=run.gpus[0],
            invocation=os.environ["INVOCATION_ID"],
            start=state["step"],
            board_before=before,
            cursor=cursor,
        )
        state["runs"].append(session)
        torch.cuda.synchronize()
        subtotal = 0
        since = perf_counter()
        for i in range(state["step"] + 1, steps + 1):
            index = (i - 1) % 14830 + 1
            batch = earlier.data(sources, index)
            subtotal = subtotal + task.update(net, opt, batch, mode, i, steps)
            if i % 128 and i % 14830:
                continue
            summary = describe(subtotal, i - state["step"])
            use = guard(start)
            end = perf_counter()
            state["history"].append(
                dict(first=state["step"] + 1, last=i, seconds=end - since, **summary)
            )
            state["step"] = i
            print(
                "fit",
                mode,
                i,
                round(summary["nll"], 5),
                round(summary["correct_rate"], 4),
                round(summary["visual_loss"], 4),
                round(summary["target_variance"], 4),
                round(end - since, 2),
                use["allocated"],
                round(end - start, 2),
                flush=True,
            )
            if i % 1024 == 0 or i % 14830 == 0:
                torch.cuda.synchronize()
                IO.save(folder, net, opt, state)
                write(folder / "progress.json", state["history"][-1])
            subtotal = 0
            since = perf_counter()
        torch.cuda.synchronize()
        history = state["history"]
        snap = read(folder / "cursor.json")
        assert snap["step"] == steps == state["step"] and snap["tensors"] == IO.signature(net)
        assert history[0]["first"] == 1 and history[-1]["last"] == steps
        assert all(a["last"] + 1 == b["first"] for a, b in zip(history, history[1:]))
        examples = sum(x["examples"] for x in history)
        assert examples == 472448 * trial["traversals"]
        assert sum(x["sites"] for x in history) < bindings["total"]["more"] * trial["traversals"]
        h = folder / "history.json"
        file = folder / "weights.safetensors"
        write(h, history)
        save_file(IO.weights(net.model), str(file))
        stamp = sha(file)
        reader = Reader.load(file, checksum=stamp, arm=mode)
        final = IO.signature(net.model)
        assert final == IO.signature(reader.layer)
        assert IO.signature(net.model.local.eye) != trial["eye"]
        session.update(board_after=energy(run.gpus), cost=guard(start))
        payload = dict(
            job=meta,
            step=steps,
            runs=state["runs"],
            parameters=net.model.size(),
            examples=examples,
            paired=sum(x["pairs"] for x in history),
            time_updates=sum(x["seconds"] for x in history),
            final=final,
            weights=stamp,
            file=str(file),
            bytes=file.stat().st_size,
            eye=IO.signature(net.model.local.eye),
            history=sha(h),
            cursor=sha(folder / "cursor.json"),
            checkpoint=snap["checkpoint"],
            last=history[-1],
        )
        write(dest, payload)
        print(mode, examples, sha(dest), stamp, flush=True)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"fit": fit, "trial": trial}[command](*args)
