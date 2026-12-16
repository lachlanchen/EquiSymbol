"""Matched drawing-only and channel recovery, with one original teacher."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

from safetensors.torch import save_file
import numpy as np
import torch
from torch import nn
from equisymbol import visual_recall as recall
from equisymbol.context_reader import EYE
from research.glyph_context import train as base, drawing, emit
from research.stream_legend import read, write, sha

SEED = 603041
STEPS = 4096
PARENT = "c10c4639ba5bd2f03910b8a90ada2e2f0c7f6e8955cee298536d3d149923f332"
EARLIER = "fc02972288c7ee77983c893c56577fa00903c213f0dadaf433b9e1a2926aa565"
TRIAL = "72652e6d8de5b8fbd67ed0a5b79ef12aa9a4bf16424b876f181ecc4d67945cf5"
DRAW = "c1fada399fdcaee28c620f02ffcef597bb7ca3ce74b0497bc5dc1e9316d7877e"
EMIT = "6cb7675af236c4b00d93f9c622e86078723379461a582d52a901c84b48a2b374"
PROTOCOL = "f0d3eac045b5a1e5b1471b6ba3ad389e32b96774af26e4aa0505d7c0faa5a448"
PUBLIC = Path("evidence/stream-v1/drawing-again/")
PRIVATE = Path(".local/stream-v1/drawing-again/")
FILES = sorted(set([*base.FILES, "research/drawing_again/train.py", "equisymbol/visual_recall.py"]))


def require(f, pin):
    if not __debug__ or not pin or sha(f) != pin:
        raise ValueError(str(f))
    return read(f)


def sources():
    if sha(PUBLIC / "protocol.md") != PROTOCOL:
        raise ValueError("Unregistered")
    trial = require(base.TRIAL, TRIAL)
    p = require(base.paths("pretrain")[0], EARLIER)
    r = require(base.paths("shared")[0], PARENT)
    with torch.inference_mode(False), torch.enable_grad():
        assert trial["bindings"] == base.signature(trial["bindings"]["teacher"])
    original = require(drawing.OUTPUT, DRAW)
    native = require(emit.FREEZE, EMIT)
    assert original["fits"]["shared"] == native["bindings"]["terminals"]["shared"] == PARENT
    assert original["fits"]["pretrain"] == r["job"]["parent"] == EARLIER
    assert trial["pretrain"] == p["step"] == STEPS * 8 and r["job"]["initial_model"] == p["final"]
    return dict(
        protocol=PROTOCOL,
        earlier=EARLIER,
        parent=PARENT,
        trial=TRIAL,
        draw=DRAW,
        responses=EMIT,
        earlier_weights=p["weights"],
        parent_weights=r["weights"],
        code={f: sha(f) for f in FILES},
        seed=SEED,
        torch=str(torch.__version__),
    )


def paths(route):
    if route not in recall.ROUTES:
        raise ValueError("Unregistered intervention")
    return PUBLIC / (route + ".json"), PRIVATE / (route + ".safetensors")


def ticks():
    rng = np.random.Generator(np.random.PCG64(SEED))
    order = 8 * np.arange(STEPS) + rng.integers(8, size=STEPS)
    assert np.array_equal(order // 8, np.arange(STEPS))
    return order


def digest(x):
    return sha256(np.ascontiguousarray(x, dtype="<u4").tobytes()).hexdigest()


def schedule(keys):
    selected = ticks()
    items = keys[selected]
    assert items.shape == (STEPS, 128) and items.dtype.itemsize == 4
    source = base.draw.unpack(items)[:, :, 0]
    census = {k: int((source == j).sum()) for j, k in enumerate(base.draw.GROUPS)}
    assert sum(census.values()) == 524288 and min(census.values()) > 0
    return dict(
        ticks=digest(selected + 1),
        ordered=digest(items),
        sources=census,
        exposures=items.size,
        positions=items.size * 768,
    )


class Artist(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.context = teacher.encoder
        self.canvas = teacher.canvas
        self.names = teacher.names
        self.eval().requires_grad_(False)


class Pupil(nn.Module):
    arm = base.task.DRAW

    def __init__(self, source, route):
        super().__init__()
        self.model = recall.RecalledReader.start(source, route).adapt()


def optimizer(net):
    packets = {}
    for name, p in net.model.named_parameters():
        if not p.requires_grad:
            continue
        assert name in net.model.extras()
        peak, wd = (0.01, 0.0) if name == "gains" else (0.00025, 0.1 if p.ndim > 1 else 0.0)
        packets.setdefault((peak, wd), []).append(p)
    groups = [dict(params=g, lr=peak, peak=peak, weight_decay=wd) for (peak, wd), g in packets.items()]
    return torch.optim.AdamW(
        groups, betas=(0.9, 0.95), fused=next(net.parameters()).device.type == "cuda"
    )


def invariant(net, reference):
    pupil = net.state_dict()
    fixed = reference.state_dict()
    assert pupil.keys() - fixed.keys() == ({"gains"} if net.gains is not None else set())
    for k, v in fixed.items():
        if not k.startswith("canvas."):
            assert torch.equal(v, pupil[k]), k
    assert torch.equal(net.encoder.angle, reference.encoder.angle)
    assert all(torch.isfinite(x).all() for x in net.extras().values())
    assert net.size() == sum(net.inventory().values())
    return sum(v.numel() for k, v in fixed.items() if not k.startswith("canvas."))


def limit(t):
    state = base.original.guard(t)
    if state["wall_seconds"] >= 1800:
        raise RuntimeError("Time ceiling")
    return state


def fit(route, protocol):
    start = perf_counter()
    base.bounds(20, True)
    assert protocol == PROTOCOL
    output, target = paths(route)
    if output.exists() or target.exists():
        raise FileExistsError("Keep all fitted artifacts")
    before = sources()
    PRIVATE.mkdir(exist_ok=True, parents=True)
    with base.job(0.77) as run:
        assert run.world == 1
        b = base.energy(run.gpus)
        torch.manual_seed(SEED)
        view = base.restore("shared", PARENT, TRIAL, run.device)
        mentor = Artist(base.restore(base.task.DRAW, EARLIER, TRIAL, run.device).layer)
        net = Pupil(view.layer, route)
        opt = optimizer(net)
        assert net.model.canvas is not view.layer.canvas
        n = sum(p.numel() for p in net.parameters() if p.requires_grad)
        fixed = invariant(net.model, view.layer)
        assert n + fixed + EYE == net.model.size()
        start_sig = base.io.signature(net.model)
        info = base.io.plan.data.authenticated(base.io.plan.SOURCE)
        data = base.Windows(info, STEPS * 8, run.device)
        curriculum = schedule(data.keys)
        assert (
            curriculum["ordered"] == "1de7d3c233b3101ad1abff6060098774e30352066fcd995b9e3d546333e659c9"
        )
        assert (
            data.order["bytes_sha256"]
            == require(base.paths(base.task.DRAW)[0], EARLIER)["job"]["windows"]["bytes_sha256"]
        )
        track = []
        clock = perf_counter()
        st = 0
        for i, pos in enumerate(ticks().tolist(), 1):
            task = data.task(pos + 1, True)
            st = st + base.task.update(net, opt, i, STEPS, practice=task, mentor=mentor)
            if i % 128:
                continue
            stats = base.describe(base.task.DRAW, st, 128, i - 127)
            elapsed = perf_counter() - clock
            limits = limit(start)
            track.append(dict(first=i - 127, last=i, seconds=elapsed, **stats))
            print(
                "learn",
                route,
                i,
                round(stats["restoration"]["hidden"]["rate"], 4),
                round(stats["restoration"]["latent_distance"], 5),
                round(limits["wall_seconds"], 2),
                flush=True,
            )
            st = 0
            clock = perf_counter()
        net.eval().requires_grad_(False)
        assert fixed == invariant(net.model, view.layer)
        final = base.io.signature(net.model)
        assert start_sig != final and before == sources()
        patch = {k: v.cpu().contiguous() for k, v in net.model.extras().items()}
        save_file(patch, str(target))
        h = sha(target)
        replay = recall.restore(view, target, route=route, parent=view.fit, checksum=h)
        assert final == base.io.signature(replay.layer) and fixed == invariant(replay.layer, view.layer)
        a = base.energy(run.gpus)
        meta = dict(
            route=route,
            bindings=before,
            history=track,
            first=start_sig,
            final=final,
            file=str(target),
            weights=h,
            parameters=net.model.size(),
            inventory=net.model.inventory(),
            trainable=n,
            fixed=fixed,
            eye=EYE,
            curriculum=curriculum,
            step=i,
            before=b,
            after=a,
            cost=limit(start),
        )
        write(output, meta)
        print("terminal", sha(output), flush=True)


if __name__ == "__main__":
    fit(*sys.argv[1:])
