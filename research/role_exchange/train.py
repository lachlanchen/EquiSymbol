"""Matched continuation of a displaced-state reader through all four interventions."""

from __future__ import annotations
import gc
import os
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from equisymbol import visual_roles as v
from research import train_stream_glance as io
from research.glyph_law.inputs import bounds
from research.question_change import paths as d
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.one_field.common import device_cost
from . import course as c, batches, learn, panel as m

TRIAL = m.PUBLIC / "trial.json"
PREP = ("learn.py", "batches.py", "train.py", "test_roles.py")
CODE = (
    "research/visual_roles/learn.py",
    "research/visual_roles/batches.py",
    "research/mark_transport/transport.py",
    "research/evidence_geometry/geometry.py",
    "equisymbol/visual_roles.py",
    "equisymbol/phrase_reader.py",
    "radial/stream_image_pointer.py",
    "research/reading_transfer/interaction.py",
    "research/evidence_geometry/learning.py",
    "research/train_stream_glance.py",
    "research/stream_runtime.py",
    "research/reading_transfer/batches.py",
    "research/one_field/common.py",
    "research/train_stream_corpus.py",
)


def link(pin):
    record = c.verify(pin)
    assert len(record["summary"]["passes"]) == 2
    return dict(
        course=pin,
        assets=record["files"],
        data=record["bindings"],
        language=learn.learning.LANGUAGE,
        term=learn.learning.PAIR,
        rank=v.RANK,
        adapter=v.ENTRIES,
        code={str(k): sha(k) for k in (*CODE, *(m.CODE / s for s in PREP))},
    )


def paths(arm):
    if arm not in learn.ARMS:
        raise ValueError(arm)
    return m.HOME / arm, m.PUBLIC / (arm + ".json")


def compare(model, net, lesson, i):
    changed, gold, n, weight, trace = lesson[i]
    clean, labels, pairs = lesson.clean[i]
    assert 4 * pairs == n and (gold[:, 0] >= 0).all()
    sizes = learn.expand(clean.sizes)
    assert (sizes[:, 0] == changed.sizes[:, 0]).all()
    assert (sizes[:, 1] >= changed.sizes[:, 1]).all()
    assert (weight.view(-1, 4, 2) == weight.view(-1, 4, 2)[:, :1]).all()
    pos = trace[:, :, 0]
    assert torch.equal((pos >= 0).sum(1), v.signs(changed).sum(1))
    addr = pos.clamp_min(0) + changed.sizes[:, :1]
    assert (v.signs(changed).gather(1, addr) | (pos < 0)).all()
    assert (pos[:, :2] >= 0).all() and (pos[:, 2:] < 0).all()
    assert (trace.view(-1, 4, 2, 4, 3)[:, :, 0] == trace.view(-1, 4, 2, 4, 3)[:, :, 1]).all()
    mapping = learn.projection(trace, sizes, changed.marks.size(1))
    q = sizes[:, 0]
    valid = learn.expand(labels)
    sites = valid.clamp_min(0) // d.SPAN + q[:, None]
    first = mapping.gather(1, sites)
    last = mapping.gather(1, sites + valid.clamp_min(0) % d.SPAN)
    dest = ((first - q[:, None]) * d.SPAN + last - first).masked_fill(valid < 0, -1)
    both = dest[:, :, None] == gold[:, None, :]
    assert ((valid < 0) | both.any(2)).all() and ((gold < 0) | both.any(1)).all()
    assert torch.equal(
        mapping.gather(1, (sizes.sum(1, keepdim=True) - 1)) + 1, changed.sizes.sum(1, keepdim=True)
    )
    restored = v.Update().to(lesson.device)
    restored.load_state_dict(load_file(d.check(c.PARENT, c.WEIGHTS)), strict=True)
    assert not model.training
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=gold.is_cuda):
            reference = v.Adapted(model, restored)(changed)
            renewed = net(model, changed)
            assert torch.equal(renewed, reference)
            original = learn.expand(model(clean))
    finally:
        torch.set_deterministic_debug_mode(mode)
    k, _ = learn.transport(renewed, original, None, sizes, mapping, False)
    assert torch.isfinite(k).all() and k.min() > -1e-5
    return dict(
        n=len(gold),
        signs=int((pos >= 0).sum()),
        original_score=io.signature(model),
        original_adapter=io.signature(restored),
        same=True,
        fixed_order=True,
        clean_labels=int((valid >= 0).sum()),
        transported_labels=int((gold >= 0).sum()),
        divergence=float(k.mean()),
    )


def rehearsal(arm, lesson, model):
    net, opt = learn.start(arm, lesson.device)
    base = io.signature(net.adapter)
    initial = io.signature(net)
    end = lesson.epochs[0]
    hot = [
        max(range(end), key=lambda j: key(lesson.plan[j]))
        for key in (
            lambda p: p.width * len(p.ids),
            lambda p: p.tokens,
            lambda p: p.width * p.tokens * len(p.ids),
            lambda p: p.tokens * p.tokens * len(p.ids),
            lambda p: p.pairs,
            lambda p: p.width,
        )
    ]
    check = compare(model, net, lesson, hot[0])
    warm = []
    for step, i in enumerate(hot + list(range(8)), 1):
        u = learn.update(net, opt, model, lesson, step, i)
        assert torch.isfinite(u).all() and float(u[-1]) > 0
        if step == 1:
            assert all(p.grad is None for p in model.parameters())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        warm.append(u.tolist())
    torch.cuda.synchronize()
    first = perf_counter()
    batch = [
        learn.update(net, opt, model, lesson, k, i)
        for k, i in enumerate(np.linspace(0, end - 1, 128, dtype=np.int32).tolist(), 1 + len(warm))
    ]
    torch.cuda.synchronize()
    elapsed = perf_counter() - first
    stats = torch.stack(batch).cpu()
    assert (
        torch.isfinite(stats).all()
        and io.signature(net.adapter) != base
        and io.signature(model) == check["original_score"]
    )
    assert (stats[:, 7].sum() > 0).item() == (arm != "balanced")
    return dict(
        arm=arm,
        parameters=sum(p.numel() for p in net.parameters()),
        deployed=v.ENTRIES,
        probe=hot,
        check=check,
        early=warm[: len(hot)],
        steps=len(stats),
        seconds=elapsed,
        base=base,
        initial=initial,
        projected=elapsed / len(stats) * len(lesson.plan) * 1.5,
        mean=stats.mean(0).tolist(),
        allocated=torch.cuda.max_memory_allocated(),
    )


def trial(course):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    bounds(20, True)
    t = perf_counter()
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    b = link(course)
    with job(0.77) as run:
        assert run.world == 1
        start = energy(run.gpus)
        host = batches.Course(run.device, course)
        net = learn.backbone(read(c.OUT), run.device)
        samples = {}
        for arm in learn.ARMS:
            samples[arm] = p = rehearsal(arm, host, net)
            print("trial", arm, p["seconds"], p["allocated"], p["projected"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        assert len({f["base"] for f in samples.values()}) == 1
        allowed = all(q["projected"] < 6400 and q["allocated"] < 19 * 2**30 for q in samples.values())
        torch.cuda.synchronize()
        write(
            TRIAL,
            dict(
                bindings=b,
                checks=samples,
                steps=len(host.plan),
                traversals=host.epochs,
                admitted=allowed,
                labels=learn.LABELS,
                cost=device_cost(t, 7200),
                before=start,
                after=energy(run.gpus),
                unit=os.environ["INVOCATION_ID"],
            ),
        )
        print("done", allowed, sha(TRIAL), flush=True)


def config(pin, arm):
    spec = d.read(TRIAL, pin)
    assert spec["admitted"] and spec["bindings"] == link(spec["bindings"]["course"])
    return dict(
        arm=arm,
        trial=pin,
        condition=spec["bindings"],
        initial=spec["checks"][arm]["initial"],
        update=spec["checks"][arm]["base"],
        steps=spec["steps"],
        visits=spec["traversals"],
    )


def totals(rows, visits):
    results = []
    a = 0
    for b in visits:
        selected = [r for r in rows if r["first"] > a and r["last"] <= b]
        assert selected[0]["first"] == a + 1 and selected[-1]["last"] == b
        x = {k: sum(r["measures"][k] for r in selected) for k in learn.LABELS[:-2]}
        assert x["questions"] == 2 * x["pairs"] == read(c.OUT)["summary"]["counts"]["requests"]
        results.append(
            dict(
                **x,
                nll_per=x["nll"] / x["questions"],
                distance_per=x["distance"] / x["questions"],
                max_gradient=max(r["gradient"] for r in selected),
            )
        )
        a = b
    return results


def restore(pin, arm, trial, device="cpu"):
    folder, file = paths(arm)
    info = d.read(file, pin)
    meta = config(trial, arm)
    assert info["step"] == meta["steps"] and info["job"] == meta
    assert totals(info["history"], meta["visits"]) == info["epochs"]
    path = d.check(folder / "adapter.safetensors", info["weights"])
    net = v.Update()
    net.load_state_dict(load_file(path), strict=True)
    assert info["adapter"] == io.signature(net) != meta["update"]
    return net.to(device).eval().requires_grad_(False)


def train(arm, pin, cursor=None):
    bounds(20, True)
    t = perf_counter()
    folder, out = paths(arm)
    if (
        out.exists()
        or folder.exists() != bool(cursor)
        or cursor
        and sha(folder / "cursor.json") != cursor
    ):
        raise ValueError("Retain completed fits and authenticate recovery")
    meta = config(pin, arm)
    with job(0.77) as run:
        assert run.world == 1
        begin = energy(run.gpus)
        host = batches.Course(run.device, meta["condition"]["course"])
        backbone = learn.backbone(read(c.OUT), run.device)
        net, opt = learn.start(arm, run.device)
        assert io.signature(net) == meta["initial"] and io.signature(net.adapter) == meta["update"]
        total = len(host.plan)
        assert total == meta["steps"] and meta["visits"] == host.epochs
        if cursor:
            state = io.resume(folder, net, opt, meta)
        else:
            folder.mkdir(mode=0o700)
            state = dict(step=0, job=meta, history=[], runs=[])
        event = dict(first=state["step"] + 1, unit=os.environ["INVOCATION_ID"], before=begin)
        state["runs"].append(event)
        seq = []
        for j in range(state["step"] + 1, total + 1):
            seq.append(learn.update(net, opt, backbone, host, j, j - 1))
            if j % 128 and j not in host.epochs:
                continue
            stats = torch.stack(seq).cpu()
            assert stats.isfinite().all()
            measures = dict(zip(learn.LABELS, stats.sum(0).tolist(), strict=True))
            state["history"].append(
                dict(
                    first=state["step"] + 1,
                    last=j,
                    measures=measures,
                    gradient=float(stats[:, -1].max()),
                )
            )
            state["step"] = j
            event["after"] = energy(run.gpus)
            event["cost"] = device_cost(t, 7200)
            assert sum(r["cost"]["wall_seconds"] for r in state["runs"]) < 7200
            assert event["cost"]["allocated"] < 19 * 2**30
            n = measures["questions"]
            print(
                arm,
                j,
                total,
                round(measures["nll"] / n, 6),
                round(measures["located"] / n, 4),
                round(measures["distance"] / n, 4),
                round(event["cost"]["wall_seconds"], 2),
                flush=True,
            )
            seq = []
            if not j % 1024 or j in host.epochs:
                io.save(folder, net, opt, state)
                print("cursor", j, sha(folder / "cursor.json"), flush=True)
        scores = totals(state["history"], host.epochs)
        assert all(
            v["pictures"] == read(c.OUT)["summary"]["counts"]["drawing_presentations"] for v in scores
        )
        assert io.signature(backbone) == meta["condition"]["data"]["base"]["signature"]
        assert all(torch.isfinite(p).all() for p in net.parameters())
        target = folder / "adapter.safetensors"
        if target.exists():
            raise FileExistsError(target)
        save_file(io.weights(net.adapter), target)
        event["after"] = energy(run.gpus)
        event["cost"] = device_cost(t, 7200)
        write(
            out,
            dict(
                **state,
                epochs=scores,
                adapter=io.signature(net.adapter),
                weights=sha(target),
                bytes=target.stat().st_size,
                trained=io.signature(net),
                cursor=sha(folder / "cursor.json"),
            ),
        )
        restore(sha(out), arm, pin)
        print("terminal", arm, sha(out), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    task, *args = sys.argv[1:]
    {"trial": trial, "fit": train}[task](*args)
