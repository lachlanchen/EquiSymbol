"""Train the same released eye on the same bands, altering only latent address sets."""

import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save, load_file

from equisymbol.visual_features import Camera, PARAMETERS
from equisymbol.window_system import Reader

from . import objective as o, strips as d, study as s
from .study import c


def bind():
    return [
        s.R / "objective.py",
        s.R / "train.py",
        *d.method(),
        *d.optics(),
        s.path("strips"),
    ]


def fingerprint(camera):
    return c.digest(
        save({k: x.detach().cpu().contiguous() for k, x in camera.state_dict().items()})
    )


def original(spec):
    system = Reader.load(sha256=s.PIN, device="cpu").system
    camera = Camera()
    camera.load_state_dict(system.eye.state_dict(), strict=True)
    camera.train()
    assert sum(p.numel() for p in camera.parameters()) == PARAMETERS == 671813
    assert fingerprint(camera) == fingerprint(system.eye)
    directions = system.space.keys.detach().clone().contiguous()
    assert len(directions) == spec["directions"]
    assert c.digest(directions.numpy().tobytes()) == spec["direction_sha256"]
    return camera.cuda(), directions.cuda()


def data(spec, subset=None):
    n = subset or d.N
    assert d.N == spec["bands"] == o.TOTAL * o.BATCH // o.STEPS
    path = s.file(spec, d.BASE)
    assert path.stat().st_size == d.N * 32 * d.W
    ink = np.memmap(path, mode="c", dtype=np.uint8, shape=(d.N, 32, d.W))
    labels, geo = (
        np.load(s.file(spec, k), mmap_mode="c", allow_pickle=False)
        for k in ("labels.npy", "geometry.npy")
    )
    assert labels.shape == (d.N, d.M) and geo.shape == (d.N, d.M, 2)
    assert labels.max() < spec["directions"] and geo[..., 1].min() > 0
    assert np.all(np.diff(geo[..., 0], axis=1) >= 2) and np.isfinite(geo).all()

    def device(array):
        if n != d.N:
            array = np.concatenate([array[: n // 2], array[d.EACH : d.EACH + n // 2]])
        return torch.as_tensor(array, device="cuda")

    return device(ink), device(geo), device(labels).long()


def optimizer(net):
    return torch.optim.AdamW(
        net.parameters(),
        lr=o.rate(1),
        betas=(0.9, 0.98),
        eps=1.0e-8,
        weight_decay=0.01,
        fused=True,
    )


def plan():
    rng = np.random.Generator(np.random.PCG64(o.SEED))
    return (
        np.stack([rng.permutation(d.N) for _ in range(o.STEPS)])
        .astype("<i4")
        .reshape(o.TOTAL, o.BATCH)
    )


def main(prefit, arm, *matched):
    assert arm in o.ARMS and len(matched) == o.ARMS.index(arm)
    t, b = s.begin(
        arm,
        *bind(),
        s.R / "preflight.py",
        s.path("preflight"),
        *([s.path("point")] if matched else []),
        gpu=True,
    )
    board = s.energy.energy()
    pre = s.read("preflight", prefit)
    assert pre["verified"]
    spec = s.read("strips", pre["strips"])
    torch.manual_seed(o.SEED)
    model, directions = original(spec)
    before = fingerprint(model)
    order = plan()
    ident = c.digest(order.tobytes())
    assert ident == pre["order"] and before == pre["initial"]
    if matched:
        peer = s.read("point", matched[0])
        assert (
            peer["initial"] == before
            and peer["preflight"] == prefit
            and peer["order"] == ident
        )
        s.file(peer, "point.safetensors")
    indices = torch.from_numpy(order).to("cuda", torch.long)
    opt = optimizer(model)
    ink, geometry, labels = data(spec)
    rng = torch.Generator(device="cuda").manual_seed(o.SEED)
    logs = []
    metrics = torch.empty((o.TOTAL, 8), device="cuda")
    torch.cuda.synchronize()
    start = perf_counter()
    for j in range(o.TOTAL):
        step = j + 1
        ix = indices[j]
        batch, points = o.jitter(ink[ix], geometry[ix], rng)
        opt.param_groups[0]["lr"] = o.rate(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, info = o.objective(model, batch, points, labels[ix], directions, arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        opt.step()
        metrics[j, :7].copy_(info)
        metrics[j, 7].copy_(norm)
        if step % 256 == 0 or step == 1:
            z = metrics[max(step - 256, 0) : step].double().mean(0).cpu().numpy()
            if not np.isfinite(z).all():
                raise ArithmeticError("Non-finite gradient or likelihood")
            elapsed = perf_counter() - start
            logs.append(
                dict(step=step, mean=z.tolist(), rate=o.rate(step), seconds=elapsed)
            )
            if step % 512 == 0 or step == 1:
                print(arm, step, round(elapsed, 2), z.round(5).tolist(), flush=True)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    after = fingerprint(model)
    assert before != after
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    name = arm + ".safetensors"
    pool = {}
    pool[name] = c.install(
        s.W / name,
        lambda f: f.write(
            save({k: v.cpu().contiguous() for k, v in model.state_dict().items()})
        ),
    )
    assert pool[name] == after
    recovered = Camera()
    recovered.load_state_dict(load_file(str(s.W / name)))
    assert fingerprint(recovered) == after
    pool[arm + "-trace.npy"] = c.install(
        s.W / (arm + "-trace.npy"),
        lambda f: np.save(f, metrics.cpu().numpy(), allow_pickle=False),
    )
    jitter_hash = c.digest(rng.get_state().cpu().numpy().tobytes())
    if matched:
        assert peer["jitter"] == jitter_hash
    s.finish(
        arm,
        t,
        b,
        board=board,
        preflight=prefit,
        comparison=matched,
        order=ident,
        initial=before,
        jitter=jitter_hash,
        final=after,
        files=pool,
        parameters=PARAMETERS,
        steps=o.TOTAL,
        seed=o.SEED,
        targets=o.TOTAL * o.BATCH * d.M,
        net_seconds=seconds,
        log=logs,
        fields=[
            "loss",
            "geometry",
            "naming_with_geometry",
            "count_ratio",
            "highest_response",
            "center_response",
            "scale",
            "norm",
        ],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
