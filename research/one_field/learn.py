"""Transfer three frozen paragraph bodies to complete scanned pages."""

from __future__ import annotations
import gc
import os
import sys
import math
from statistics import median
from time import perf_counter

import torch
from safetensors.torch import save_file, load_file

from equisymbol import one_field as f, grouped_reading
from equisymbol.scan_reader import Spatial
from equisymbol.scan_intervals import marginal
from research import train_stream_glance as io
from research.context_words import train as transfer, emit
from research.document_reading import course, supervision
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import common as c, layout

TRIAL = c.PUBLIC / "trial.json"
CODE = (
    "research/one_field/learn.py",
    "research/one_field/layout.py",
    "research/context_words/emit.py",
    "research/document_reading/course.py",
    "research/document_reading/supervision.py",
    "equisymbol/scan_intervals.py",
    "research/train_stream_glance.py",
    "research/train_stream_corpus.py",
    "research/stream_runtime.py",
    "research/stream_foreign_features.py",
)


def paths(arm):
    if arm not in c.ORDER:
        raise ValueError("Unknown visual body")
    return c.PUBLIC / (arm + ".json"), c.PRIVATE / arm


def binding(choice, fields, prior):
    if not __debug__ or not all((choice, fields, prior)):
        raise ValueError("Training bindings required")
    layout.restore(choice, "cpu")
    study = emit.closed(prior)["bindings"]
    src = supervision.verify(fields)
    assert set(study["fits"]) == set(c.ORDER)
    assert src["active"] == 37120 and src["questions"] == 37366
    assert src["views"] == 73412 and src["inventory"]["fields"] == 137542
    return dict(
        **c.bind(c.RULE, *CODE),
        choice=choice,
        fields=fields,
        prior=prior,
        bodies=study["fits"],
        questions=src["active"],
        views=src["views"],
        windows=src["inventory"]["fields"],
        seed=c.SEED,
        torch=str(torch.__version__),
    )


def orders(data):
    # A question can occur in both the observed and supplied views.
    assert len(data.orders) == 6 and len(data.queries) == 73412
    assert len(data.windows) == 137542
    assert [int((data.queries[:, 5] == i).sum()) for i in range(2)] == [36600, 36812]
    return [(k, b) for k, traverse in enumerate(data.orders) for b in traverse]


def budget(measured, tasks):
    if set(measured) != set(c.ORDER):
        raise ValueError("Need every optical learner")

    def project(info):
        samples = info["times"]
        assert len(samples) == 128 and all(math.isfinite(t) and t > 0 for t in samples)
        return max(median(samples), sum(samples) / len(samples))

    seconds = 1.20 * max(project(x) for x in measured.values())
    for n in (6, 4, 3, 2, 1):
        schedule = [(k, v) for k, v in tasks if k < n]
        steps, key = course.digest(schedule)
        if steps and seconds * steps < 2100:
            return dict(steps=steps, order=key, epochs=n, seconds=seconds * steps)
    return dict(steps=0, order=None, epochs=0, seconds=None)


def model(b, arm, device):
    torch.manual_seed(c.SEED)
    rec = b["bodies"][arm]
    photo, folder = transfer.paths(arm)
    assert sha(photo) == rec["receipt"]
    assert read(photo)["weights"] == rec["reader"]
    base = grouped_reading.restore(
        folder / "weights.safetensors", rec["reader"], "deletion", device
    ).layer
    return f.Document(base).to(device)


def setup(b, arm, device):
    net = model(b, arm, device).train()
    params = net.additional()
    assert all(p.requires_grad for p in params.values())
    assert all(not p.requires_grad for p in net.base.parameters())
    shared = io.signature(net.base)
    holder = torch.nn.ParameterList(list(params.values()))
    opt = torch.optim.AdamW(holder.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    meta = dict(
        parent=shared,
        initial=io.signature(holder),
        parameters=sum(p.numel() for p in holder),
        entries=list(params),
    )
    return net, holder, opt, meta


def step(net, opt, item, data, j, total):
    rate = 0.001 * course.rate(j, total)
    opt.param_groups[0]["lr"] = rate
    batch = data.batch(item)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=data.device.type, dtype=torch.bfloat16, enabled=data.bank.is_cuda):
        logits = net(batch.field, data.bank)
    costs = marginal(
        logits.float(),
        batch.offsets,
        batch.owners,
        batch.cases,
        batch.sites,
        torch.zeros_like(batch.sites),
    )
    loss = (costs * batch.weight).mean()
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0, foreach=True)
    opt.step()
    return torch.stack([loss.detach(), costs.detach().mean(), grad]), batch.cases


@torch.no_grad()
def zero(net, data, longest):
    batch = data.batch(longest)
    plain = Spatial(net.base, "original").to(data.device).eval()
    expected = plain(batch.field, data.bank)
    results = {}
    for mode in (False, True):
        with torch.autocast(device_type=data.device.type, dtype=torch.bfloat16, enabled=mode):
            old = plain(batch.field, data.bank) if mode else expected
            current = net(batch.field, data.bank)
        assert torch.equal(old, current) and torch.isfinite(current).any(1).all()
        results["bf16" if mode else "float"] = list(current.shape)
    return results


def check_grads(net, require_all):
    entries = net.additional()
    g = torch.stack([p.grad.detach().float().square().sum() for p in entries.values()])
    assert torch.isfinite(g).all() and g.max() > 0
    assert all(p.grad is None for p in net.base.parameters())
    if require_all:
        assert bool((g > 0).all())
    return [k for k, v in zip(entries, g.tolist(), strict=True) if v > 0]


def probe(b, data, tasks, arm, t):
    longest = max((item for _, item in tasks), key=lambda x: x.width * x.windows)
    device = data.device
    net, holder, opt, meta = setup(b, arm, device)
    first = zero(net, data, longest)
    vals, _ = step(net, opt, longest, data, 1, len(tasks))
    assert torch.isfinite(vals).all() and io.signature(holder) != meta["initial"]
    assert io.signature(net.base) == meta["parent"]
    grads = check_grads(net, False)
    assert "before.weight" in grads and "ends.weight" in grads
    del net, holder, opt
    gc.collect()
    torch.cuda.empty_cache()
    net, holder, opt, initial = setup(b, arm, device)
    assert initial == meta
    torch.cuda.synchronize(device)
    records = []
    times = []
    for j, (_, item) in enumerate(tasks[:128], 1):
        a = perf_counter()
        current, _ = step(net, opt, item, data, j, len(tasks))
        torch.cuda.synchronize(device)
        times.append(perf_counter() - a)
        records.append(current)
    assert torch.isfinite(torch.stack(records)).all()
    assert io.signature(holder) != meta["initial"] and io.signature(net.base) == meta["parent"]
    last = check_grads(net, True)
    return dict(
        meta=meta,
        zero=first,
        window=[longest.windows, longest.width],
        stress=vals.tolist(),
        initial_active=grads,
        final_active=last,
        times=times,
        cost=c.device_cost(t),
    )


def trial(choice, fields, prior):
    _, t = c.setup([TRIAL], cpu=False)
    b = binding(choice, fields, prior)
    with job(0.73) as run:
        assert run.world == 1
        start = energy(run.gpus)
        data = course.Course(run.device)
        tasks = orders(data)
        measured = {}
        for arm in c.ORDER:
            info = probe(b, data, tasks, arm, t)
            measured[arm] = info
            print("tested", arm, round(median(info["times"]), 5), info["cost"]["allocated"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        assert len({x["meta"]["initial"] for x in measured.values()}) == 1
        schedule = budget(measured, tasks)
        ok = schedule["epochs"] > 0
        write(
            TRIAL,
            dict(
                bindings=b,
                arms=measured,
                reset=True,
                admitted=ok,
                schedule=schedule,
                cost=c.device_cost(t),
                board=[start, energy(run.gpus)],
            ),
        )
        print("terminal trial", ok, schedule["epochs"], sha(TRIAL), flush=True)


def verify_trial(pin):
    if not pin or sha(TRIAL) != pin:
        raise ValueError("Training trial missing")
    x = read(TRIAL)
    b = x["bindings"]
    assert x["reset"] and x["admitted"] and b == binding(b["choice"], b["fields"], b["prior"])
    return x


def weights(net):
    return {k: p.detach().contiguous().cpu() for k, p in net.additional().items()}


def restore_corrections(body, arm, pin, prior):
    out, folder = paths(arm)
    file = folder / "delta.safetensors"
    if not pin or sha(out) != pin:
        raise ValueError("Missing terminal adapter")
    x = read(out)
    assert x["job"]["arm"] == arm and x["job"]["trial"] == prior
    assert x["job"]["parent"] == io.signature(body) and sha(file) == x["weights"]
    assert x["step"] == x["updates"] == x["job"]["schedule"]["steps"]
    net = f.Document(body).to(next(body.parameters()).device).assign(load_file(file))
    assert io.signature(net) == x["final"] and net.base is body
    return net.eval().requires_grad_(False)


def fit(arm, trial_pin, cursor=None):
    out, folder = paths(arm)
    if folder.exists() != bool(cursor):
        raise FileExistsError("Keep prior work intact")
    _, t = c.setup([out], cpu=False)
    x = verify_trial(trial_pin)
    b = x["bindings"]
    choice = x["schedule"]
    with job(0.73) as run:
        assert run.world == 1
        before = energy(run.gpus)
        data = course.Course(run.device)
        tasks = [(k, v) for k, v in orders(data) if k < choice["epochs"]]
        total = choice["steps"]
        assert course.digest(tasks) == (total, choice["order"])
        net, holder, opt, config = setup(b, arm, run.device)
        assert x["arms"][arm]["meta"] == config
        job_meta = dict(arm=arm, trial=trial_pin, schedule=choice, **config)
        if cursor:
            if sha(folder / "cursor.json") != cursor:
                raise ValueError("Supply the signed restart point")
            state = io.resume(folder, holder, opt, job_meta)
        else:
            folder.mkdir(parents=True)
            state = dict(job=job_meta, runs=[], step=0, history=[])
        event = dict(invocation=os.environ["INVOCATION_ID"], first=state["step"] + 1, before=before)
        state["runs"].append(event)
        seen = 0
        arrays = []
        for j in range(state["step"] + 1, total + 1):
            epoch, task = tasks[j - 1]
            vals, n = step(net, opt, task, data, j, total)
            arrays.append(vals)
            seen += n
            if j % 128 == 0 or j == total:
                stats = torch.stack(arrays)
                assert torch.isfinite(stats).all()
                loss, nll, grad = stats.mean(0).tolist()
                state["history"].append(
                    dict(
                        epoch=epoch,
                        first=state["step"] + 1,
                        last=j,
                        cases=seen,
                        objective=loss,
                        nll=nll,
                        grad=grad,
                        maximum=stats[:, 2].max().item(),
                    )
                )
                seen = 0
                arrays = []
                state["step"] = j
                event["cost"] = c.device_cost(t)
                event["after"] = energy(run.gpus)
                assert sum(k["cost"]["wall_seconds"] for k in state["runs"]) < 3600
                print(
                    "fit",
                    arm,
                    j,
                    total,
                    epoch,
                    round(nll, 5),
                    round(event["cost"]["wall_seconds"], 2),
                    flush=True,
                )
                if j % 1024 == 0 or j == total:
                    ticket = io.save(folder, holder, opt, state)
                    print("cursor", j, ticket["tensors"], sha(folder / "cursor.json"), flush=True)
        count = sum(r["cases"] for r in state["history"])
        assert count == choice["epochs"] * b["views"]
        assert io.signature(net.base) == config["parent"] and io.signature(holder) != config["initial"]
        final = io.signature(net)
        file = folder / "delta.safetensors"
        if file.exists():
            raise FileExistsError(file)
        save_file(weights(net), file)
        clone = f.Document(net.base).to(run.device).assign(load_file(file))
        assert io.signature(clone) == final and clone.base is net.base
        event["cost"] = c.device_cost(t)
        event["after"] = energy(run.gpus)
        assert sum(k["cost"]["wall_seconds"] for k in state["runs"]) < 3600
        write(
            out,
            dict(
                **state,
                updates=total,
                questions=b["questions"],
                view_exposures=count,
                weights=sha(file),
                bytes=file.stat().st_size,
                final=final,
                original=io.signature(net.base),
                corrected=io.signature(holder),
                cursor=sha(folder / "cursor.json"),
                cost=event["cost"],
            ),
        )
        check = restore_corrections(net.base, arm, sha(out), trial_pin)
        assert io.signature(check) == final
        print("terminal", arm, total, sha(out), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    op, *args = sys.argv[1:]
    {"trial": trial, "fit": fit}[op](*args)
