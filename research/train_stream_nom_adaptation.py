"""Change the reader of the manuscript. Keep the symbols themselves frozen."""

from __future__ import annotations
import hashlib
from math import cos, pi
import sys
import time

import numpy as np
from safetensors.torch import save_file
import torch

from radial.stream_typebank import Matcher
from research import prepare_stream_nom_adaptation as data
from research.train_stream_typebank import objective, lattice, distort
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.stream_foreign_features import resources

SEED = 848118
STEPS = 8192
FIT = data.PUBLIC / "fit.json"
WEIGHTS = data.PRIVATE / "reader.safetensors"
PARENT = data.fixed.OPTICS / "reader.safetensors"


def sources(pin):
    m, symbols, bank = data.verify(pin)
    paths = [
        "research/" + name + ".py"
        for name in (
            "train_stream_nom_adaptation",
            "train_stream_typebank",
            "stream_runtime",
            "stream_foreign_features",
        )
    ]
    binding = dict(
        projection=pin,
        encoder=sha(PARENT),
        bank=m["bindings"]["bank"],
        software={p: sha(p) for p in paths},
    )
    assert binding["encoder"] == m["bindings"]["encoder"] and len(symbols) == len(bank)
    return m, bank, binding


def schedule(t):
    if not 1 <= t <= STEPS:
        raise ValueError("update")
    if t <= 400:
        return 0.00018 * t / 400
    f = (t - 400) / (STEPS - 400)
    return 0.00018 * (0.55 + 0.45 * cos(pi * f))


def draws(seed, real, fonts, steps):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randint(real, (steps, 128), generator=gen)
    b = torch.randint(fonts, (steps, 128), generator=gen)
    return torch.cat([a, b + real], dim=1)


def batch(x, rng, geom):
    """First sixty-four samples are clean impressions. The other 192 vary."""
    return torch.cat([x[:64, None].float() / 255, distort(x[64:], geom, rng)], dim=0)


def cost_check(start):
    x = resources(start)
    if (
        x["swap"]
        or x["wall_seconds"] > 5400
        or x["allocated"] > 16 * 2**30
        or x["cgroup_peak"] > 12 * 2**30
    ):
        raise RuntimeError("allocation outside limits")
    return x


def train(pin):
    start = time.perf_counter()
    if WEIGHTS.exists() or FIT.exists():
        raise ValueError("cannot replace the reader")
    m, archive, binding = sources(pin)
    with np.load(data.SAMPLES, allow_pickle=False) as f:
        real = len(f["real"])
        fonts = len(f["fonts"])
        samples = np.concatenate([f["real"], f["fonts"]])
        labels = np.concatenate([f["label"], f["addresses"]])
        assert samples.shape == (len(labels), 48, 48) and samples.dtype == np.uint8
        assert labels.min() >= 0 and labels.max() < len(archive) and len(set(labels)) == m["union"]
        assert real == m["real"]["retained"] and fonts == m["printed"]["samples"]
    order = draws(SEED, real, fonts, STEPS)
    seen = torch.bincount(order.flatten(), minlength=len(labels))
    order_digest = hashlib.sha256(order.numpy().astype("<i4").tobytes()).hexdigest()
    assert order.shape == (STEPS, 256) and seen.sum() == STEPS * 256
    detail = dict(
        seen_real=int((seen[:real] > 0).sum()),
        seen_fonts=int((seen[real:] > 0).sum()),
        used=len(set(labels[seen.numpy() > 0])),
        sha=order_digest,
        least_real=int(seen[:real].min()),
        least_font=int(seen[real:].min()),
    )
    with job(0.63) as runner:
        assert runner.world == 1 and "4090" in torch.cuda.get_device_name()
        device = runner.device
        torch.manual_seed(SEED)
        rng = torch.Generator(device=device).manual_seed(SEED)
        net = Matcher.restore(PARENT, binding["encoder"]).net
        initial = {k: v.detach().clone() for k, v in net.named_parameters()}
        count = sum(p.numel() for p in net.parameters())
        assert count == 908352
        net = net.to(device=device, memory_format=torch.channels_last).train()
        x = torch.as_tensor(samples, device=device)
        y = torch.as_tensor(labels, dtype=torch.long, device=device)
        ids = order.to(device)
        # Never optimize the reference directions. Normalization is inside objective.
        fixed = archive.to(device)
        assert not fixed.requires_grad
        opt = torch.optim.AdamW(
            net.parameters(), lr=schedule(1), betas=(0.9, 0.99), weight_decay=0.02, fused=True
        )
        base = lattice(device)
        stats = torch.zeros(3, device=device)
        prior = 0
        trace = []
        torch.cuda.synchronize()
        clock = time.perf_counter()
        for t, row in enumerate(ids, 1):
            opt.param_groups[0]["lr"] = schedule(t)
            opt.zero_grad(set_to_none=True)
            z = batch(x[row], rng, base)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vectors = net(z)
            loss, correct = objective(vectors, fixed, y[row])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            stats += torch.stack([loss.detach(), correct, norm.detach()])
            if t in (1, 32) or t % 256 == 0:
                mean = (stats / (t - prior)).cpu().tolist()
                if not np.isfinite(mean).all():
                    raise ArithmeticError("training failure")
                trace.append(
                    dict(
                        step=t,
                        loss=mean[0],
                        match=mean[1],
                        before_clip=mean[2],
                        seconds=time.perf_counter() - clock,
                    )
                )
                if t <= 32 or t % 1024 == 0:
                    print("update", trace[-1], flush=True)
                prior = t
                stats.zero_()
        assert prior == STEPS and torch.equal(fixed.cpu(), archive)
        state = {k: v.detach().cpu().contiguous() for k, v in net.eval().state_dict().items()}
        assert all(torch.isfinite(v).all() for v in state.values())
        changes = sum(int(torch.count_nonzero(v != state[k])) for k, v in initial.items())
        assert changes > 0 and sources(pin)[2] == binding
        temp = WEIGHTS.with_suffix(".partial")
        save_file(state, str(temp))
        back = Matcher.restore(temp, sha(temp)).net.state_dict()
        assert all(torch.equal(back[k], v) for k, v in state.items())
        cost = cost_check(start)
        temp.rename(WEIGHTS)
        write(
            FIT,
            dict(
                bindings=binding,
                updates=STEPS,
                seed=SEED,
                total=STEPS * 256,
                unmodified=STEPS * 64,
                changed_parameters=changes,
                draws=detail,
                rows=len(fixed),
                trainable=count,
                added=0,
                weights=sha(WEIGHTS),
                size=WEIGHTS.stat().st_size,
                trace=trace,
                cost=cost,
            ),
        )
        print(sha(FIT), cost, flush=True)


def restore(pin):
    if not __debug__ or sha(FIT) != pin:
        raise ValueError("need external fit digest")
    doc = read(FIT)
    m, archive, binding = sources(doc["bindings"]["projection"])
    assert doc["bindings"] == binding and sha(WEIGHTS) == doc["weights"] and doc["rows"] == len(archive)
    return doc, m, Matcher.restore(WEIGHTS, doc["weights"])


if __name__ == "__main__":
    train(*sys.argv[1:])
