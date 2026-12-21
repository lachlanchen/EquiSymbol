"""Matched training orders for the role of distance geometry in latent prediction."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import torch
from safetensors.torch import load_file, save_file
from research.stream_runtime import job
from research.follow_ink import machine
from . import fit, features, compose
from .study import E, M, R, MODEL, c, rank, SEED, admission, publish, receive

MODES = ("predict", "place", "equi", "scale", "rotate")
SEEDS = tuple(range(SEED, SEED + 5))
FOLDERS = {"equi": MODEL / "equi", "controls": MODEL / "controls"}
PLAN = "71ca0189840b2023437c8c5f22a092d2e8b10b0d60c1291e3cf42a5b93f4153b"


def orders(n, seed):
    g = torch.Generator().manual_seed(seed)
    perm = torch.stack([torch.randperm(n, generator=g) for _ in range(fit.EPOCHS)])
    return perm, c.digest(perm.numpy().astype("<i8").tobytes())


def intact_free(pin, device):
    """No intact examples or targets are read in this process."""
    meta = receive("features", pin)
    data = load_file(c.check(features.FILE, meta["digest"]))
    valid = torch.arange(4) < data["count"][:, None]
    if len(valid) != 3472 or valid.sum().item() != 10403:
        raise ValueError("Missing candidates")
    return tuple(
        x.to(device)
        for x in (data["query"], data["key"], valid, data["correct"], data["count"])
    )


def rotation_index(rows, sizes):
    indices = []
    for row, n in zip(rows, sizes, strict=True):
        if n != len(row["spans"]) or not 2 <= n <= 4:
            raise ValueError("Wrong layout")
        k = 1 + int(rank("rotate", row["key"])[:8], 16) % (n - 1)
        indices.append([(i + k) % n if i < n else i for i in range(4)])
    return torch.tensor(indices, dtype=torch.long)


def distances(t, valid):
    """Compute unordered squared distances in double precision, normalised by 2d."""
    n = valid.sum(-1)
    m = valid[:, :, None] & valid[:, None, :]
    a = t.double()
    gram = (a @ a.transpose(1, 2)) / a.shape[-1]
    v = gram.diagonal(dim1=-2, dim2=-1)
    D = ((v[:, :, None] + v[:, None, :]) * 0.5 - gram) * m
    weight = D.sum((1, 2)) / (n * (n - 1))
    return D, weight


def audit(x, valid, idx, y):
    D, weight = distances(x, valid)
    n = valid.sum(-1)
    if not D.isfinite().all() or weight.min() < 0:
        raise ValueError("Invalid distances")
    # Two reproducible sets of probabilities per page, including both target addresses.
    active = valid[:, :, None] & valid[:, None, :]
    edges = active & (~torch.eye(4, device=x.device, dtype=torch.bool))
    scores = (
        x.new_tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 1.0, 2.0, 3.0]], dtype=torch.float64)[
            None
        ]
        * valid[:, None]
    )
    p = scores / scores.sum(-1, keepdim=True)
    e = p - (torch.arange(4, device=x.device) == y[:, :, None]).double()
    direct = (e @ x.double()).square().mean(-1)
    via = -((e @ D) * e).sum(-1)
    target = weight[:, None] * e.square().sum(-1)

    def worst(z):
        return z.abs().max().item()

    rot = x.gather(1, idx[:, :, None].expand_as(x))
    other, w2 = distances(rot, valid)
    on_two = n == 2
    drift = dict(
        distances=worst(direct - via),
        scale=worst((target - direct)[on_two]),
        rotate=worst((via + ((e @ other) * e).sum(-1))[on_two]),
        weight=worst(weight - w2),
    )
    if max(drift.values()) >= 1e-10:
        raise ArithmeticError(drift)
    hi = D.masked_fill(~edges, -torch.inf).amax((1, 2))
    lo = D.masked_fill(~edges, torch.inf).amin((1, 2))
    summary = {}
    for count in (2, 3, 4):
        keep = n == count
        if keep.any():
            m = weight[keep]
            gap = (hi - lo)[keep]
            summary[str(count)] = dict(
                pages=int(keep.sum()),
                weight_mean=m.mean().item(),
                weight_min=m.min().item(),
                weight_max=m.max().item(),
                mean_spread=gap.mean().item(),
                largest_spread=gap.max().item(),
                changed=int(
                    ((direct - target).abs().max(-1).values[keep] > 1e-10).sum()
                ),
            )
    return weight.float(), rot, dict(drift=drift, by_number=summary)


def run_fits(phase, primary, folder, device):
    initial, checksum = fit.transfer(device)
    if checksum != primary["initial"]:
        raise ValueError("Initial condition changed")
    meta = primary["features"]
    verify = {}
    if phase == "equi":
        batches = {"equi": intact_free(meta, device)}
    else:
        _, _, items = fit.load_data(meta, device)
        q, k, valid, y, x = items
        rows = compose.serving(primary["source"], "teaching")
        idx = rotation_index(rows, valid.sum(-1).tolist()).to(device)
        scale, rot, verify = audit(x, valid, idx, y)
        batches = dict(
            predict=items,
            place=items,
            scale=(q, k, valid, y, scale),
            rotate=(q, k, valid, y, rot),
        )
    files = {}
    results = {}
    perms = {}
    for seed in SEEDS:
        order, h = orders(3472, seed)
        perms[str(seed)] = h
        if seed == SEED and h != primary["order"]:
            raise ValueError("Wrong order in original fit")
        plan = order.to(device)
        for mode, course in batches.items():
            if seed == SEED and mode in fit.MODES:
                continue
            key = f"{mode}-{seed}"
            at = machine.now()
            net, scores, steps = fit.train(initial, course, mode, plan)
            elapsed = machine.now() - at
            results[key] = dict(updates=steps, elapsed_s=elapsed, epochs=scores)
            path = folder / (key + ".safetensors")
            save_file(
                {k: x.cpu().contiguous() for k, x in net.state_dict().items()}, path
            )
            files[key] = c.sha(path)
            test = fit.context.restore(path, files[key], device)
            if not all(
                torch.equal(x, test.state_dict()[k])
                for k, x in net.state_dict().items()
            ):
                raise ArithmeticError("Restore")
    expected = 5 if phase == "equi" else 18
    if len(files) != expected:
        raise ArithmeticError("Incomplete fits")
    return dict(
        files=files,
        orders=perms,
        results=results,
        initial=checksum,
        geometry=verify,
        training_s=sum(r["elapsed_s"] for r in results.values()),
    )


def main(phase, pin):
    if phase not in FOLDERS:
        raise ValueError("Unknown study")
    tick = admission(phase, 20)
    c.check(E / "geometry.md", PLAN)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    dest = FOLDERS[phase]
    if dest.exists():
        raise FileExistsError(dest)
    prior = receive("equi", pin) if phase == "controls" else None
    fitted = prior["fit"] if prior else pin
    primary = receive("fit", fitted)
    with TemporaryDirectory(dir=MODEL) as tmp:
        box = Path(tmp) / phase
        box.mkdir()
        with job(0.78) as owner:
            assert len(owner.gpus) == 1
            start = machine.sample(owner.gpus[0])
            stats = run_fits(phase, primary, box, owner.device)
            end = machine.sample(owner.gpus[0])
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("Card limit")
        if prior is not None and prior["orders"] != stats["orders"]:
            raise ValueError("Training order")
        box.rename(dest)
    publish(
        phase,
        dict(**stats, fit=fitted, previous=pin, before=start, after=end, peak=peak),
        tick,
        R / "geometry.py",
        R / "fit.py",
        R / "features.py",
        R / "compose.py",
        M / "visual_quote.py",
        M / "ink_context.py",
        "research/stream_runtime.py",
        "research/follow_ink/machine.py",
        E / "geometry.md",
        E / "fit.json",
        *([E / "equi.json"] if prior is not None else []),
        *(dest / (k + ".safetensors") for k in stats["files"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
