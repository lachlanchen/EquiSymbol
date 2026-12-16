"""Fit word localization and a compact CTC camera, one experiment on one GPU."""

from __future__ import annotations
from hashlib import sha256
import gc
import os
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from equisymbol import scan_pixels as px, scan_vision as vision, visual_features as lines
from research.glyph_context import train as context
from research.glyph_law.inputs import bounds
from research.stream_foreign_features import resources
from research.stream_runtime import job
from research.stream_legend import read, sha, write
from research.train_stream_corpus import energy
from research.train_stream_glance import signature
from research.visual_features import train as features
from . import archives as a, projection as p, learning as l


PLANNED = "b08710ad2597eb6aca7dfc03b4f91dac7981f297d5fe4b53bb0b924db8386a17"
CODE = (
    "equisymbol/scan_vision.py",
    "equisymbol/visual_features.py",
    "equisymbol/context_reader.py",
    "research/document_reading/learning.py",
    "research/document_reading/optics.py",
    "research/visual_features/train.py",
    "research/glyph_context/train.py",
)
K = 2**30


def paths(role):
    if role not in l.ROLES:
        raise ValueError("No such optical system")
    return a.PUBLIC / (role + ".json"), a.PRIVATE / (role + ".safetensors")


def model(role, device):
    return (vision.Detector() if role == "locate" else lines.Camera()).to(device)


def cost(start):
    r = resources(start)
    if (
        r["wall_seconds"] > 2400
        or r["allocated"] > 21 * K
        or r["swap"]
        or r["cgroup_peak"] > 20 * K
        or "4090" not in r["name"]
    ):
        raise RuntimeError("Optical budget exceeded", r)
    return r


def digest(x):
    a0 = x.detach().cpu().contiguous().numpy() if torch.is_tensor(x) else x
    return sha256(np.ascontiguousarray(a0)).hexdigest()


def work(role):
    return (
        ("page.u8", "owner.i16", "box.f32", "order.jsonl.gz")
        if role == "locate"
        else ("crops.u8", "codes.u8", "order.jsonl.gz")
    )


def signed(role, projection, pins=()):
    if (
        not __debug__
        or role not in l.ROLES
        or sha(a.PUBLIC / "optics.md") != PLANNED
        or len(pins) != (3 if role == "read" else 0)
    ):
        raise ValueError("Inconsistent training specification")
    return dict(
        protocol=PLANNED,
        projection=projection,
        design=p.DESIGN,
        role=role,
        context=list(pins),
        code={k: sha(k) for k in CODE},
        seed=602990 + int(role == "read"),
        torch=str(torch.__version__),
    )


def chosen(reader, space):
    from radial.ilm.paper import BookInput

    # Match printed cells, never their hidden spelling metadata.
    words = BookInput("trained").stream(" " + px.ALPHABET).blind().cells
    addresses = {(g.width, g.height, g.rgba): j for j, g in enumerate(space.register)}
    indices = [addresses[(g.width, g.height, g.rgba)] for g in words]
    subset = torch.tensor(indices, device=reader.device)
    labels = space.labels[subset]
    if len(set(labels.tolist())) != 95:
        raise ValueError("Visually indistinguishable benchmark pictures")
    keys = space.keys[labels[1:]]
    if not torch.isfinite(keys).all() or keys.shape != (94, 256):
        raise ValueError("Bad directions")
    return keys, space.observations[subset], words


def parent(pins, device):
    trial, shared, original = pins
    reader = context.restore("shared", shared, trial, device)
    camera = features.restore("joint", original, reader)
    k, bank, glyphs = chosen(reader, camera.space)
    return reader, camera.net, k, bank, glyphs


def restore(role, pin, device):
    header, path = paths(role)
    if not __debug__ or not pin or sha(header) != pin:
        raise ValueError("Unverified optical fit")
    m = read(header)
    b = m["binding"]
    if (
        b != signed(role, b["projection"], b["context"])
        or sha(path) != m["weights"]
        or m["updates"] != m["probe"]["plan"]["steps"]
        or len(m["log"]) != m["probe"]["plan"]["epochs"]
    ):
        raise ValueError("Invalid optical state")
    n = model(role, device)
    n.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    if signature(n) != m["final"] or any(not torch.isfinite(v).all() for v in n.state_dict().values()):
        raise ValueError("Damaged weights")
    return n.eval().requires_grad_(False), m


def material(role, report, device, pins):
    def use(filename, dtype, shape):
        data = np.memmap(p.FOLDER / filename, dtype=dtype, mode="c", shape=shape)
        x = torch.from_numpy(data).to(device)
        return x

    n = report["n_pages"]
    if role == "locate":
        dataset = l.Crops(
            use("page.u8", "u1", (n, px.SIDE, px.SIDE)),
            use("owner.i16", "<i2", (n, px.GRID, px.GRID)),
            use("box.f32", "<f4", (n, p.UBOX, 4)),
        )
        return dataset, {}, None
    reader, cam, keys, bank, glyphs = parent(pins, device)
    # All references are frozen. Only the terminal camera initialization is copied.
    init = {k: v.detach().cpu().clone() for k, v in cam.state_dict().items()}
    bindings = dict(active=digest(keys), bank=digest(bank), initial=signature(cam), reader=reader.fit)
    count = report["n_crops"]
    dataset = l.Samples(
        use("crops.u8", "u1", (count, 32, px.W)), use("codes.u8", "u1", (count, px.CAP)).int(), keys
    )
    return dataset, bindings, init


def setup(role, device, seed, init):
    torch.manual_seed(seed)
    net = model(role, device)
    if init is not None:
        net.load_state_dict(init, strict=True)
    net = net.train().requires_grad_(True).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.0001, weight_decay=0.01, betas=(0.9, 0.999), fused=True
    )
    return net, optimizer, torch.Generator(device=device).manual_seed(seed)


def step(net, opt, rng, data, idx, i, total, role):
    opt.zero_grad(set_to_none=True)
    lr = l.rate(i, total, role)
    opt.param_groups[0]["lr"] = lr
    loss, measured = l.training_loss(net, role, data, idx, rng, True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.cat([measured, norm.detach().view(1)])


def probe(data, role, indices, device, seed, init):
    net, opt, rng = setup(role, device, seed, init)
    first = signature(net)
    times = []
    for j in range(128):
        torch.cuda.synchronize()
        t = perf_counter()
        values = step(net, opt, rng, data, indices[j], j, len(indices), role)
        torch.cuda.synchronize()
        times.append(perf_counter() - t)
        if not torch.isfinite(values).all():
            raise RuntimeError("Nonfinite timing trial")
    after = signature(net)
    if first == after:
        raise RuntimeError("No trial update")
    return dict(timing=times, initial=first, discarded=after, plan=l.budget(times, len(indices), role))


def run(role, projection, *pins):
    start = perf_counter()
    os.umask(0o077)
    bounds(20, True)
    header, path = paths(role)
    trial = header.with_suffix(".trial.json")
    if any(k.exists() for k in (header, path, trial)):
        raise FileExistsError("Preserve the optical experiment")
    bind = signed(role, projection, pins)
    summary = p.check(projection, work(role))
    eligible = [i for i in p.order() if i["fold"] == "training"]
    if len(eligible) != summary["cohort"]["training"]["pages"]:
        raise ValueError("Split mismatch")
    seed = bind["seed"]
    schedule = l.patches if role == "locate" else l.slices
    with job(0.85) as run:
        device = run.device
        first = energy(run.gpus)
        if len(run.gpus) != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("Use one 4090")
        data, bound, init = material(role, summary, device, pins)

        def make(e):
            return torch.from_numpy(schedule(eligible, seed, e)).to(device)

        initial = make(0)
        print("loaded", role, cost(start), flush=True)
        test = probe(data, role, initial, device, seed, init)
        plan = test["plan"]
        print("preflight", role, plan, flush=True)
        write(trial, dict(binding=bind, probe=test, receipt=bound, cost=cost(start)))
        gc.collect()
        torch.cuda.empty_cache()
        if not plan["epochs"]:
            raise RuntimeError("One epoch will exceed planned resources")
        net, opt, rng = setup(role, device, seed, init)
        if signature(net) != test["initial"] or opt.state:
            raise ArithmeticError("Trial reset failed")
        n = 0
        history = []
        training = perf_counter()
        for j in range(plan["epochs"]):
            opened = perf_counter()
            indices = make(j) if j else initial
            values = torch.empty((len(indices), 7), device=device)
            for i, rows in enumerate(indices.unbind(0)):
                values[i] = step(net, opt, rng, data, rows, n, plan["steps"], role)
                n += 1
                if n % 500 == 0:
                    current = values[max(0, i - 499) : i + 1].mean(0)
                    if not torch.isfinite(current).all():
                        raise ArithmeticError("Nonfinite update")
                    print(
                        "update",
                        role,
                        n,
                        [round(z, 5) for z in current.tolist()],
                        round(perf_counter() - training, 2),
                        flush=True,
                    )
            torch.cuda.synchronize()
            if not torch.isfinite(values).all():
                raise ArithmeticError("Nonfinite training metrics")
            history.append(
                dict(
                    epoch=j + 1,
                    order=digest(indices),
                    generator=digest(rng.get_state()),
                    steps=n,
                    means=values.double().mean(0).tolist(),
                    maximum_norm=values[:, -1].max().item(),
                    signature=signature(net),
                    seconds=perf_counter() - opened,
                )
            )
            print("epoch", role, j + 1, n, cost(start), flush=True)
        elapsed = perf_counter() - training
        if n != plan["steps"] or n != len(initial) * len(history) or test["initial"] == signature(net):
            raise ArithmeticError("Incomplete fit")
        raw = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
        if any(not torch.isfinite(v).all() for v in raw.values()):
            raise ArithmeticError("Invalid terminal state")
        tmp = path.with_suffix(".part")
        if tmp.exists():
            raise FileExistsError(tmp)
        save_file(raw, str(tmp))
        recovered = model(role, "cpu")
        recovered.load_state_dict(load_file(str(tmp)), strict=True)
        if signature(recovered) != signature(net):
            raise ArithmeticError("Restore failed")
        tmp.rename(path)
        record = dict(
            format="scan-optics/1",
            binding=bind,
            probe=test,
            probe_sha256=sha(trial),
            log=history,
            camera=bound,
            initial=test["initial"],
            final=signature(net),
            updates=n,
            parameters=sum(p.numel() for p in net.parameters()),
            buffers=sum(p.numel() for p in net.buffers()),
            bytes=path.stat().st_size,
            weights=sha(path),
            seconds_in_loop=elapsed,
            before=first,
            after=energy(run.gpus),
            cost=cost(start),
        )
        write(header, record)
        pin = sha(header)
        restore(role, pin, "cpu")
        print("terminal", role, record["weights"], pin, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
