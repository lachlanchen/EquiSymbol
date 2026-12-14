"""Whole-optimizer admission test. No fitted tensors leave the process."""

from __future__ import annotations

from time import perf_counter
from statistics import median
import sys
import numpy as np
import torch
from torch import distributed as dist

from radial.stream_selection_base import lexicon
from radial.stream_visual_encoder import Painter, Configuration
from research import stream_visual_pretraining as core
from research import prepare_stream_pages as source
from research.stream_legend import write, sha
from research.stream_runtime import job
from research.train_stream_corpus import optimizer, energy
from research.stream_foreign_features import resources

CHECK = (
    "research/stream_visual_pretraining.py",
    "research/measure_stream_pages.py",
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
    "research/stream_foreign_features.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_scalar.py",
)


def bind():
    return {k: sha(k) for k in CHECK}


def sealed(owner, pin):
    if owner.master:
        info = source.authenticated(pin)
        stamp = bind()
    else:
        info = stamp = None
    if owner.world > 1:
        args = [info, stamp]
        dist.broadcast_object_list(args, 0, device=owner.device)
        info, stamp = args
    assert source.sha(source.SOURCE) == pin and stamp == bind()
    return info, stamp


def setup(owner):
    torch.manual_seed(core.SEED)
    model = Painter(Configuration()).to(owner.device)
    opt = optimizer(model, 0.0)
    train = owner.distribute(model, broadcast_buffers=False)
    return model, train, opt


def cost(owner, begin):
    v = resources(begin)
    assert v["allocated"] <= 15 * 2**30 and v["cgroup_peak"] <= 28 * 2**30 and v["swap"] == 0
    return owner.objects(v)


def identification(net):
    # A small all-parameter sketch for synchronization. Full hashes at release.
    values = torch.stack([v.detach().float().square().mean() for v in net.parameters()])
    assert torch.isfinite(values).all()
    return values.cpu().numpy().tobytes().hex()


def test(owner, pin, mb, steps):
    start = perf_counter()
    assert owner.world in (1, 2) and mb in (16, 32, 64) and 4 <= steps <= 256
    dest = source.PUBLIC / f"preflight-{owner.world}-{mb}.json"
    if dest.exists():
        raise FileExistsError(dest)
    energy0 = energy(owner.gpus)
    info, code = sealed(owner, pin)
    pages = core.Pages(lexicon()[0], "fit")
    assert pages.source.binary == info["fit"]["binary"]
    views = core.Images.load(owner.device)
    model, net, opt = setup(owner)
    prior = identification(model)
    size = 128
    micro = size // mb
    assert micro % owner.world == 0
    g = np.random.default_rng(core.SEED)
    n = sum(map(len, pages.rows))
    total = (steps + 4) * size
    j = g.choice(n, total, replace=False)
    offsets = np.cumsum([0, *[len(r) for r in pages.rows]])
    files = np.searchsorted(offsets[1:], j, side="right")
    keys = np.stack((files, j - offsets[files]), 1).astype(np.uint64).reshape(-1, micro, mb, 2)
    assert max(map(len, pages.rows)) < 2**32
    trace = []
    torch.cuda.synchronize()
    owner.barrier()
    if owner.master:
        print("initialized", model.sizes(), round(perf_counter() - start, 2), flush=True)

    def measured():
        torch.cuda.synchronize()
        return perf_counter()

    for step, batch in enumerate(keys):
        t0 = measured()

        def get(ix):
            values = pages.pull(batch[ix])
            return core.fetch(views, values, step * micro + ix)

        losses = core.update(net, opt, owner, micro, 0.00015 * min((step + 1) / 16, 1), get)
        losses = owner.sum(losses)
        losses[[0, -1]] /= owner.world
        elapsed = measured() - t0
        reading = core.report(losses[1:-1])
        event = dict(
            update=step + 1,
            seconds=elapsed,
            loss=losses[0].item(),
            norm=losses[-1].item(),
            measured=reading,
        )
        trace.append(event)
        if owner.master and (step < 4 or (step + 1) % 16 == 0):
            print(
                step + 1,
                round(event["loss"], 4),
                round(event["norm"], 3),
                round(elapsed, 4),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    new = identification(model)
    assert prior != new and len(set(owner.objects(new))) == 1
    assert all(v.grad is not None and v.grad.isfinite().all() for v in model.parameters())
    evidence = cost(owner, start)
    energy1 = energy(owner.gpus)
    if not owner.master:
        return
    s = [item["seconds"] for item in trace[4:]]
    m = median(s)
    glyphs = size * source.WINDOW
    result = dict(
        source=pin,
        code=code,
        devices=owner.gpus,
        sizes=model.sizes(),
        updated=True,
        retained=False,
        optimizer="AdamW",
        dtype="bf16",
        batch=size,
        micro=mb,
        warmup=4,
        steps=steps,
        trace=trace,
        median_seconds=m,
        mean_seconds=sum(s) / len(s),
        throughput=glyphs / m,
        hours_for_one_pass=m * info["fit"]["pages"] / size / 3600,
        elapsed=perf_counter() - start,
        usage=evidence,
        energy=[energy0, energy1],
    )
    write(dest, result)
    print(
        "reset",
        sha(dest),
        round(m, 5),
        round(glyphs / m),
        round(result["hours_for_one_pass"], 2),
        flush=True,
    )


def main(pin, width="32", steps="48"):
    with job(0.61) as owner:
        test(owner, pin, int(width), int(steps))


if __name__ == "__main__":
    main(*sys.argv[1:])
