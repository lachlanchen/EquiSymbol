"""Adapt exactly the corrections used by Page and 384 displacement coefficients."""

from __future__ import annotations
import gc
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import torch
from safetensors.torch import load_file, save_file

from equisymbol.word_displacement import RelativePage, CONDITIONS
from research import train_stream_glance as io
from research.document_reading import course
from research.one_field import common as c
from research.page_memory import learn as baseline
from research.question_change import paths as authenticated
from research.stream_legend import sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy


OUT = Path("evidence/stream-v1/word-displacement")
WORK = Path(".local/stream-v1/word-displacement")
TRIAL = OUT / "trial.json"
CODE = [
    "equisymbol/page_memory.py",
    "equisymbol/word_displacement.py",
    "research/word_displacement/learn.py",
    "research/page_memory/learn.py",
    "research/page_memory/data.py",
    "equisymbol/scan_plane.py",
]


def paths(condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown fit condition")
    return OUT / (condition + ".json"), WORK / condition


def inputs(trial, page):
    admit = baseline.admit(trial)
    ref = authenticated.read(baseline.paths("page")[0], page)
    task = ref["job"]
    assert task["trial"] == trial and task["schedule"] == admit["schedule"]
    assert ref["updates"] == ref["step"] == task["schedule"]["steps"]
    assert task["arm"] == "page"
    assert task["initial"] == admit["arms"]["page"]["meta"]["initial"]
    return dict(
        trial=trial,
        page=page,
        code={k: sha(k) for k in CODE},
        protocol=sha(OUT / "protocol.md"),
        proof=sha(OUT / "kernel.json"),
        seed=baseline.SEED,
        original=admit["bindings"],
        schedule=admit["schedule"],
        content=task["initial"],
        parent=task["parent"],
    )


def model(spec, condition, device):
    body = baseline.restore_base(spec["original"], device)
    torch.manual_seed(spec["seed"])
    net = RelativePage(body, condition).to(device).train()
    weights = net.added()
    assert all(x.requires_grad for x in weights.values())
    assert not any(x.requires_grad for x in body.parameters())
    assert io.signature(body) == spec["parent"]
    initial = torch.nn.ParameterList(
        [v for k, v in weights.items() if k != "layout_weights"]
    )
    assert io.signature(initial) == spec["content"]
    assert (
        net.layout_weights.numel() == 384
        and not net.layout_weights.count_nonzero().item()
    )
    holder = torch.nn.ParameterList(list(weights.values()))
    assert sum(x.numel() for x in holder) == 1620192 + 384
    opt = torch.optim.AdamW(
        holder.parameters(), lr=0.0003, weight_decay=0.01, fused=True
    )
    return net, holder, opt


def course_of(spec, device):
    dataset = baseline.PageData(device)
    plan = spec["schedule"]
    tasks = [(i, t) for i, t in baseline.old.orders(dataset) if i < plan["epochs"]]
    assert len(tasks) >= 144 and course.digest(tasks) == (plan["steps"], plan["order"])
    return dataset, tasks


def probe(b, condition, data, tasks, stress):
    net, holder, opt = model(b, condition, data.device)
    initial = io.signature(holder)
    record = []
    checks = baseline.closure(net, data, stress[0])
    for j, item in enumerate(stress, 1):
        probe, _ = baseline.step(net, opt, item, data, j, len(tasks))
        assert torch.isfinite(probe).all()
        record.append(probe.tolist())
    del net, holder, opt
    net, holder, opt = model(b, condition, data.device)
    assert io.signature(holder) == initial
    stats, times = [], []
    for j, (_, item) in enumerate(tasks[:144], 1):
        start = perf_counter()
        line, _ = baseline.step(net, opt, item, data, j, len(tasks))
        stats.append(line)
        torch.cuda.synchronize()
        if j > 16:
            times.append(perf_counter() - start)
    assert torch.isfinite(torch.stack(stats)).all()
    assert (
        net.layout_weights.isfinite().all()
        and (net.layout_weights.abs().sum((1, 2, 3)) > 0).all()
    )
    assert io.signature(net.base) == b["parent"] and io.signature(holder) != initial
    forecast = 1.2 * max(median(times), sum(times) / len(times)) * len(tasks)
    assert math.isfinite(forecast) and forecast > 0
    return dict(
        checks=checks,
        stress=record,
        first144=torch.stack(stats).mean(0).tolist(),
        initial=initial,
        times=times,
        forecast=forecast,
    )


def trial(pm_trial, page):
    _, clock = c.setup([TRIAL], cpu=False)
    b = inputs(pm_trial, page)
    with job(0.77) as run:
        assert run.world == 1
        before = energy(run.gpus)
        data, tasks = course_of(b, run.device)
        stress = baseline.stress_samples(data, tasks)
        report = {}
        for arm in CONDITIONS:
            row = probe(b, arm, data, tasks, stress)
            report[arm] = row
            print(arm, len(tasks), row["forecast"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        assert len({r["initial"] for r in report.values()}) == 1
        ok = max(v["forecast"] for v in report.values()) <= 4500
        write(
            TRIAL,
            dict(
                inputs=b,
                conditions=report,
                admitted=ok,
                reset=True,
                cost=c.device_cost(clock),
                before=before,
                after=energy(run.gpus),
            ),
        )
        print("terminal trial", ok, sha(TRIAL), flush=True)


def admit(pin):
    x = authenticated.read(TRIAL, pin)
    b = x["inputs"]
    assert x["reset"] and x["admitted"] and b == inputs(b["trial"], b["page"])
    return x


def restore(body, condition, pin, trial):
    path, folder = paths(condition)
    r = authenticated.read(path, pin)
    assert r["job"]["condition"] == condition and r["job"]["trial"] == trial
    assert r["step"] == r["job"]["schedule"]["steps"] == r["updates"]
    assert r["view_exposures"] == 73412 * r["job"]["schedule"]["epochs"]
    assert io.signature(body) == r["parent"]
    tensor = folder / "delta.safetensors"
    authenticated.check(tensor, r["weights"])
    net = (
        RelativePage(body, condition)
        .to(next(body.parameters()).device)
        .restore(load_file(tensor))
    )
    assert net.base is body and io.signature(net) == r["final"]
    return net


def fit(condition, pin, cursor=None):
    out, folder = paths(condition)
    if folder.exists() != bool(cursor):
        raise FileExistsError("Preserve all earlier work")
    _, t = c.setup([out], cpu=False)
    x = admit(pin)
    spec = x["inputs"]
    with job(0.77) as run:
        assert run.world == 1
        before = energy(run.gpus)
        data, tasks = course_of(spec, run.device)
        total = len(tasks)
        net, holder, opt = model(spec, condition, run.device)
        initial = io.signature(holder)
        assert x["conditions"][condition]["initial"] == initial
        meta = dict(
            trial=pin, condition=condition, schedule=spec["schedule"], initial=initial
        )
        if cursor:
            authenticated.check(folder / "cursor.json", cursor)
            state = io.resume(folder, holder, opt, meta)
        else:
            folder.mkdir(parents=True)
            state = dict(job=meta, runs=[], step=0, history=[])
        event = dict(
            invocation=os.environ["INVOCATION_ID"],
            first=state["step"] + 1,
            before=before,
        )
        state["runs"].append(event)
        lines = []
        seen = 0
        for j in range(state["step"] + 1, total + 1):
            epoch, task = tasks[j - 1]
            obs, n = baseline.step(net, opt, task, data, j, total)
            lines.append(obs)
            seen += n
            if j % 128 and j != total:
                continue
            stats = torch.stack(lines)
            assert torch.isfinite(stats).all()
            cost, nll, g = stats.mean(0).tolist()
            state["history"].append(
                dict(
                    epoch=epoch,
                    first=state["step"] + 1,
                    last=j,
                    cases=seen,
                    objective=cost,
                    nll=nll,
                    grad=g,
                    maximum=stats[:, 2].max().item(),
                )
            )
            state["step"] = j
            seen = 0
            lines = []
            event["cost"] = c.device_cost(t)
            event["after"] = energy(run.gpus)
            assert sum(k["cost"]["wall_seconds"] for k in state["runs"]) < 5400
            print(
                "fit",
                condition,
                j,
                total,
                epoch,
                round(nll, 5),
                round(event["cost"]["wall_seconds"], 3),
                flush=True,
            )
            if j % 1024 == 0 or j == total:
                io.save(folder, holder, opt, state)
                print("cursor", j, sha(folder / "cursor.json"), flush=True)
        views = sum(k["cases"] for k in state["history"])
        assert views == 73412 * spec["schedule"]["epochs"]
        assert (
            io.signature(net.base) == spec["parent"] and io.signature(holder) != initial
        )
        assert (
            net.layout_weights.isfinite().all()
            and (net.layout_weights.abs().sum((1, 2, 3)) > 0).all()
        )
        path = folder / "delta.safetensors"
        if path.exists():
            raise FileExistsError(path)
        save_file(baseline.weights(net), path)
        signature = io.signature(net)
        check = (
            RelativePage(net.base, condition).to(run.device).restore(load_file(path))
        )
        assert io.signature(check) == signature
        event["cost"] = c.device_cost(t)
        event["after"] = energy(run.gpus)
        write(
            out,
            dict(
                **state,
                updates=total,
                questions=37120,
                view_exposures=views,
                weights=sha(path),
                bytes=path.stat().st_size,
                parameters=1620192 + 384,
                final=signature,
                parent=io.signature(net.base),
                corrected=io.signature(holder),
                cursor=sha(folder / "cursor.json"),
                cost=event["cost"],
                coefficients=net.layout_weights.detach().cpu().tolist(),
            ),
        )
        restore(net.base, condition, sha(out), pin)
        print("terminal", condition, total, sha(out), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    mode, *args = sys.argv[1:]
    {"trial": trial, "fit": fit}[mode](*args)
