"""Fit the two memory scopes without moving any shared language parameter."""

from __future__ import annotations
import gc
import sys
import os
import math
from statistics import median
from time import perf_counter
import torch
from safetensors.torch import save_file, load_file

from equisymbol.page_memory import PageReader, ARMS
from equisymbol.geometry_system import reconstruct
from equisymbol.scan_intervals import marginal
from research import train_stream_glance as io
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import write, sha
from research.document_reading import course
from research.one_field import common as c, learn as old, layout
from research.evidence_geometry import selection, release as back
from research.question_change import paths as d
from . import prepare as a
from .data import PageData

SEED = 617250
TRIAL = a.PUBLIC / "trial.json"
TRAIN = "bc8cdeba33ad282faaf054d3382d6596a257c7b5e4f55ec912e9f6467262b5ff"
ROUTER = "606c84a9cdb188e79a9815fc1a1c31568c73a048204ea950c600d0fe2b2fc89a"
FILES = (
    "research/document_reading/course.py",
    "equisymbol/scan_reader.py",
    "research/page_memory/learn.py",
    "research/page_memory/data.py",
    "research/one_field/learn.py",
    "research/one_field/common.py",
    "research/one_field/layout.py",
    "research/train_stream_glance.py",
    "research/train_stream_corpus.py",
    "research/stream_runtime.py",
    "research/stream_foreign_features.py",
    "equisymbol/geometry_system.py",
    "research/evidence_geometry/release.py",
    "research/evidence_geometry/selection.py",
)


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Use the specified memory scope")
    return a.PUBLIC / (arm + ".json"), a.PRIVATE / arm


def bindings(nomination):
    auth = a.verified(TRAIN)
    decision = selection.verify(nomination)
    release = back.verify(decision["release"])
    arm = decision["short"]
    assert arm in ("posterior", "forecast")
    identity = release["models"][arm]["manifest"]
    spec = d.read(back.header(arm), identity)
    assert spec["files"]["phrases"]["sha256"] == auth["bindings"]["lexicon"]
    layout.restore(ROUTER, "cpu")
    return dict(
        nomination=nomination,
        training=TRAIN,
        layout=ROUTER,
        name=arm,
        language=decision["release"],
        manifest=identity,
        reader=spec["files"]["reader"]["sha256"],
        code={k: sha(k) for k in FILES},
        seed=SEED,
        torch=str(torch.__version__),
    )


def restore_base(b, device):
    root = back.header(b["name"])
    header = d.read(root, b["manifest"])
    w = root.parent / header["files"]["reader"]["path"]
    d.check(w, b["reader"])
    model = reconstruct(32768, load_file(w))
    assert model.fuse.weight.abs().max().item() > 0
    return model.to(device)


def setup(b, arm, device):
    base = restore_base(b, device)
    torch.manual_seed(SEED)
    net = PageReader(base, arm).to(device).train()
    holder = torch.nn.ParameterList(list(net.added().values()))
    assert all(p.requires_grad for p in holder)
    assert all(not p.requires_grad for p in net.base.parameters())
    opt = torch.optim.AdamW(holder.parameters(), lr=0.0003, weight_decay=0.01, fused=True)
    info = dict(
        parent=io.signature(base),
        initial=io.signature(holder),
        parameters=sum(p.numel() for p in holder),
        names=list(net.added()),
    )
    assert info["parameters"] == 1620192
    return net, holder, opt, info


def rate(j, total):
    if not 1 <= j <= total or total < 2:
        raise ValueError("Update outside the prescribed course")
    warm = math.ceil(total * 0.06)
    x = max(0.0, (j - warm) / (total - warm))
    return 0.0003 * (j / warm if j <= warm else 0.55 + 0.45 * math.cos(x * math.pi))


def step(net, opt, item, data, j, total):
    opt.param_groups[0]["lr"] = rate(j, total)
    inputs, batch = data.scan(item)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=data.device.type, dtype=torch.bfloat16, enabled=data.bank.is_cuda):
        logits = net(inputs)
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
    g = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0, foreach=True)
    opt.step()
    return torch.stack([loss.detach(), costs.detach().mean(), g]), batch.cases


def schedule(measurements, plans):
    if tuple(measurements) != ARMS:
        raise ValueError("Require both training studies")

    def slow(rec):
        t = rec["times"]
        if len(t) != 128 or not all(math.isfinite(x) and x > 0 for x in t):
            raise ValueError("Missing step timings")
        return max(sum(t) / len(t), median(t))

    per = 1.2 * max(map(slow, measurements.values()))
    for n in (6, 4, 3, 2, 1):
        steps, stamp = course.digest((k, b) for k, b in plans if k < n)
        if steps and steps * per <= 2100:
            return dict(epochs=n, steps=steps, seconds=steps * per, order=stamp)
    return dict(epochs=0, steps=0, seconds=None, order=None)


def stress_samples(corpus, tasks):
    largest = max((s for _, s in tasks), key=lambda s: s.windows * s.width)
    runs = int(corpus.lengths.argmax())
    which = int(corpus.windows[runs, -1])
    widest = next(s for _, s in tasks if which in s.views)
    most = max((s for _, s in tasks), key=lambda s: s.windows * corpus.indexes(s)[1])
    return [largest, widest, most]


@torch.no_grad()
def closure(net, corpus, item):
    scan, _ = corpus.scan(item)
    net.eval()
    out = []
    for mode in (False, True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode):
            expected = net.base(scan.field)
            adapted = net(scan)
        assert torch.isfinite(adapted).any(1).all()
        eps = 0.25 if mode else 0.00025
        torch.testing.assert_close(adapted, expected, rtol=0, atol=eps)
        valid = torch.isfinite(expected)
        error = float((adapted[valid] - expected[valid]).abs().max())
        out.append(
            dict(
                error=error,
                shape=list(adapted.shape),
                bf16=mode,
                positions=int(scan.coverage.sum().round()),
            )
        )
    net.train()
    return out


def probe(b, arm, corpus, plans, largest, t):
    device = corpus.device
    net, holder, opt, config = setup(b, arm, device)
    results = []
    for j, item in enumerate(largest, 1):
        same = closure(net, corpus, item) if j == 1 else None
        log, _ = step(net, opt, item, corpus, j, len(plans))
        assert torch.isfinite(log).all() and io.signature(holder) != config["initial"]
        results.append(
            dict(
                rows=item.windows,
                marks=item.width,
                runs=corpus.indexes(item)[1],
                check=same,
                costs=log.tolist(),
            )
        )
    del net, holder, opt
    gc.collect()
    torch.cuda.empty_cache()
    net, holder, opt, again = setup(b, arm, device)
    assert again == config
    times = []
    records = []
    for j, (_, item) in enumerate(plans[:144], 1):
        a0 = perf_counter()
        line, _ = step(net, opt, item, corpus, j, len(plans))
        torch.cuda.synchronize()
        if j > 16:
            times.append(perf_counter() - a0)
        records.append(line)
    assert torch.isfinite(torch.stack(records)).all()
    assert io.signature(holder) != config["initial"] and config["parent"] == io.signature(net.base)
    assert not any(p.grad is not None for p in net.base.parameters())
    for layer in net.memory:
        assert layer.keys.weight.grad.abs().max() > 0 and layer.project.weight.grad.abs().max() > 0
    # Compare one question alone and grouped, using the exact updated weights.
    net.eval()
    row = next(i for i, z in enumerate(corpus.queries) if z[-1] == 0 and z[1] == 1)
    task = course.Selection((row,), 1, int(corpus.queries[row, 2]))
    batch, _ = corpus.scan(task)
    with torch.no_grad():
        peer = PageReader(net.base, "local" if arm == "page" else "page").to(device).restore(net.added())
        comparison = net(batch)
        local = peer(batch)
        torch.testing.assert_close(comparison, local, rtol=0, atol=0.00025)
        assert torch.equal(comparison.argmax(-1), local.argmax(-1))
    return dict(meta=config, tried=results, times=times, single_winner_equal=True, cost=c.device_cost(t))


def trial(nomination):
    _, t = c.setup([TRIAL], cpu=False)
    b = bindings(nomination)
    with job(0.77) as run:
        assert run.world == 1
        before = energy(run.gpus)
        corpus = PageData(run.device)
        plans = old.orders(corpus)
        largest = stress_samples(corpus, plans)
        measured = {}
        for arm in ARMS:
            measured[arm] = probe(b, arm, corpus, plans, largest, t)
            print("tested", arm, median(measured[arm]["times"]), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        assert measured["page"]["meta"] == measured["local"]["meta"]
        chosen = schedule(measured, plans)
        ok = chosen["epochs"] > 0
        write(
            TRIAL,
            dict(
                bindings=b,
                arms=measured,
                reset=True,
                admitted=ok,
                schedule=chosen,
                cost=c.device_cost(t),
                before=before,
                after=energy(run.gpus),
            ),
        )
        print("terminal trial", ok, chosen, sha(TRIAL), flush=True)


def admit(pin):
    x = d.read(TRIAL, pin)
    b = x["bindings"]
    assert x["admitted"] and x["reset"] and b == bindings(b["nomination"])
    assert x["schedule"]["seconds"] <= 2100
    return x


def weights(net):
    return {k: p.detach().contiguous().cpu() for k, p in net.added().items()}


def restore(body, arm, pin, trial):
    out, folder = paths(arm)
    r = d.read(out, pin)
    assert r["job"]["arm"] == arm and r["job"]["trial"] == trial
    assert r["step"] == r["updates"] == r["job"]["schedule"]["steps"]
    assert r["view_exposures"] == 73412 * r["job"]["schedule"]["epochs"]
    assert io.signature(body) == r["original"] == r["job"]["parent"]
    file = folder / "delta.safetensors"
    d.check(file, r["weights"])
    net = PageReader(body, arm).to(next(body.parameters()).device).restore(load_file(file))
    assert io.signature(net) == r["final"] and net.base is body
    return net


def fit(arm, trial_pin, cursor=None):
    out, folder = paths(arm)
    if folder.exists() != bool(cursor):
        raise FileExistsError("Keep prior work intact")
    _, t = c.setup([out], cpu=False)
    x = admit(trial_pin)
    b = x["bindings"]
    choice = x["schedule"]
    with job(0.77) as run:
        assert run.world == 1
        before = energy(run.gpus)
        data = PageData(run.device)
        tasks = [(k, v) for k, v in old.orders(data) if k < choice["epochs"]]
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
        assert count == choice["epochs"] * 73412
        assert io.signature(net.base) == config["parent"] and io.signature(holder) != config["initial"]
        final = io.signature(net)
        file = folder / "delta.safetensors"
        if file.exists():
            raise FileExistsError(file)
        save_file(weights(net), file)
        clone = PageReader(net.base, arm).to(run.device).restore(load_file(file))
        assert io.signature(clone) == final and clone.base is net.base
        event["cost"] = c.device_cost(t)
        event["after"] = energy(run.gpus)
        assert sum(k["cost"]["wall_seconds"] for k in state["runs"]) < 3600
        write(
            out,
            dict(
                **state,
                updates=total,
                questions=37120,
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
        check = restore(net.base, arm, sha(out), trial_pin)
        assert io.signature(check) == final
        print("terminal", arm, total, sha(out), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    op, *args = sys.argv[1:]
    {"trial": trial, "fit": fit}[op](*args)
