"""Teach a position distribution and discard it before deployment."""

from __future__ import annotations
from math import isfinite
from time import perf_counter
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from research import train_stream_image_pointer as original
from research.stream_attention_transfer import Teaching, COUNT
from research.stream_legend import sha, read, write
from radial.stream_attention_transfer import ARMS, visual, positions

loader = original.loader
lens = original.lens
digest = original.digest
tensors = original.tensors
parameters = original.parameters
HERE = Path("evidence/stream-v1/visual-selection/attention/transfer/")
ROOT = Path(".local/stream-v1/visual-selection/attention/transfer/")
RULE = "117bdf2391dfe784d2948c7c0e8efc343005df39d87bbd241dfccd1c6195a4f7"
SCRIPT = "research/train_stream_attention_transfer.py"
EYES = {"alone": "image", "native": "native", "partner": "partner", "shifted": "partner"}
LENS = "a37fc821d55042b9322e52fffe15861cd8700db33d8be01131386d27403c8ecc"
POSITIONS = "58f4ec14d1b552a0ca977ead570150afd3855ec56352c28ee139cb24048f4169"
TARGET = {
    "image": None,
    "native": "1184406f482275bb137c68479809e709a73f2f930befb8c43c2bd75c56423e80",
    "partner": "5c497e42bf78aa9862ea93098b7c5c6c21a6d1ce82968602671579cde3c46c34",
}


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Choose a registered teacher condition")
    return HERE / ("fit-" + arm + ".json"), ROOT / (arm + ".safetensors")


def record(arm, pin):
    if not __debug__ or pin != RULE or sha(HERE / "design.md") != pin:
        raise ValueError("Missing or changed registration")
    name = EYES[arm]
    origin = original.record(name, LENS, POSITIONS, TARGET[name])
    return dict(
        arm=arm,
        source=origin,
        rule=pin,
        bindings={
            f: sha(f)
            for f in (
                SCRIPT,
                "research/stream_attention_transfer.py",
                "radial/stream_attention_transfer.py",
            )
        },
    )


def checked(arm, pin):
    path, file = paths(arm)
    if not pin or sha(path) != pin:
        raise ValueError("Require an independently recorded fit measurement")
    info = read(path)
    assert info["arm"] == arm and str(file) == info["file"] and sha(file) == info["weights"]
    assert info["seed"] == loader.SEED and len(info["epochs"]) == loader.EPOCHS
    assert info["requests"] == 433430 and info["updates"] == 13575 and info["cost"]["swap"] == 0
    assert info["cost"]["allocated"] < 21 * 2**30 and info["cost"]["cgroup_peak"] <= 20 * 2**30
    assert info["cost"]["wall_seconds"] < 14400
    r = record(arm, RULE)
    assert r == {k: info[k] for k in r}
    return info


def complete(pins):
    items = {arm: checked(arm, pin) for arm, pin in zip(ARMS, pins, strict=True)}
    for name in ("start", "sites", "dimensions", "requests", "seed"):
        assert len({str(v[name]) for v in items.values()}) == 1
    assert len({tuple(e["order"] for e in v["epochs"]) for v in items.values()}) == 1
    assert len({x["weights"] for x in items.values()}) == 4
    return items


def update(net, bank, optimizer, page, labels, rate):
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.zero_grad(set_to_none=True)
    logits, losses, kl = net(page, bank, labels)
    (losses + kl).mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        exact = (logits.argmax(1, keepdim=True) == labels).any(1)
        return losses.detach(), exact, norm, kl.detach()


def verify_batch(page):
    """Recompute the permitted columns from image keys, without any spelling."""
    filtered = visual(page)
    xy = filtered.source.cpu().numpy()
    sizes = filtered.sizes.cpu().numpy()
    cols = filtered.layout.cpu().numpy()
    for keys, (q, p), features in zip(xy, sizes, cols, strict=True):
        assert np.array_equal(positions(keys[: q + p], int(q)), features[: q + p])
        assert not features[q + p :].any() and not keys[q + p :].any()


@torch.inference_mode()
def check_transfer(net, training, bank):
    """Describe the auxiliary law before discarding its head. Training records only."""
    if net.head is None:
        return None
    from research.stream_attention_transfer import teacher, discrepancy

    net.eval()
    ids = np.arange(16, dtype="i8")
    n = training.rows[ids]
    width = int(np.max(n["question"].astype(int) + n["page"].astype(int)))
    page, _ = training.batch(width, ids)
    verify_batch(page)
    _, h = net.student(visual(page), bank, states=True)
    y = net.head(h)
    m, t = teacher(page.attention, page.sizes, net.student.arm == "shifted")
    loss = discrepancy(y, m, t)
    stats = []
    # Use a separate float64 calculation for the divergence and the headwise certificate.
    for a, b, mask, r in zip(page.attention, y, m, loss, strict=True):
        q = b[mask].double().softmax(0)
        ref = 2.0 ** (-a[mask].double() / 6)
        p = ref / ref.sum(0)
        if net.student.arm == "shifted":
            p = p.roll(len(p) // 2, 0)
        kl = (p * (p.log() - q.log())).sum(0)
        assert abs(float(kl.mean() - r)) < 1.0e-4 and (kl > -1e-12).all()
        d = (p.sqrt() - q.sqrt()).square().sum(0)
        assert (kl + 1e-12 >= d).all()
        v = p.topk(2, dim=0).values
        gap = v[0].sqrt() - v[1].sqrt()
        strict = gap > 0
        exact = p.argmax(0) == q.argmax(0)
        cert = gap.square() > 2 * kl + 1.0e-12
        assert not (cert & ~exact).any()
        stats.append(
            dict(
                positions=len(p),
                heads=len(kl),
                unique=int(strict.sum()),
                matched=int((exact & strict).sum()),
                certified=int(cert.sum()),
                mean_kl=float(kl.mean()),
                root_squared=float(d.mean()),
            )
        )
    return stats


def train(arm, pin):
    t = perf_counter()
    lens.numerical()
    torch.set_num_threads(1)
    source = EYES[arm]
    evidence = [LENS, POSITIONS, TARGET[source]]
    ROOT.mkdir(parents=True, exist_ok=True)
    path, file = paths(arm)
    tmp = file.with_suffix(".partial")
    if any(p.exists() for p in [path, file, tmp]):
        raise FileExistsError("Keep earlier states and receipts")
    contract = record(arm, pin)
    original.checks(source, *evidence)
    print("verified", arm, round(perf_counter() - t, 2), flush=True)
    with lens.job(0.826) as run:
        energy_before = lens.energy(run.gpus)
        device = run.device
        training = loader.Measurements.load(source, device)
        bank = torch.from_numpy(np.load(lens.DIR / "bank.npy", allow_pickle=False)).to(device)
        rows = training.rows
        assert len(rows) == 67442 and bank.shape == (10832, 384) and bank.dtype == torch.float16
        schedule = loader.plans(rows)
        order = [loader.fingerprint(v) for v in schedule]
        total = sum(map(len, schedule))
        assert total == 13575
        torch.manual_seed(loader.SEED)
        net = Teaching(arm)
        orig = tensors(net.student)
        torch.manual_seed(loader.SEED + 1)
        net.to(device).train()
        optimizer = parameters(net, True)
        steps = 0
        seen = 0
        trace = []
        epochs = []
        torch.cuda.synchronize()
        init = perf_counter() - t
        print("ready", arm, total, net.student.dimensions(), training.cut, round(init, 1), flush=True)
        clock = perf_counter()
        for number, batches in enumerate(schedule, 1):
            d0 = perf_counter()
            stats = torch.zeros((4, 2), device=device, dtype=torch.float64)
            norms = torch.zeros((len(batches),), device=device)
            nsites = 0
            for j, (n, ids) in enumerate(batches):
                page, truth = training.batch(n, ids)
                if j in (0, len(batches) - 1):
                    verify_batch(page)
                steps += 1
                rate = loader.learning_rate(steps, total)
                losses, hits, norm, kl = update(net, bank, optimizer, page, truth, rate)
                norms[j] = norm
                lang = torch.as_tensor(np.array(rows["task"][ids], dtype=np.int64), device=device)
                for i, mask in enumerate((lang == 0, lang == 1)):
                    stats[0, i] += mask.sum()
                    stats[1, i] += (losses.double() * mask).sum()
                    stats[2, i] += (hits & mask).sum()
                    stats[3, i] += (kl.double() * mask).sum()
                nsites += int((rows["question"][ids] + rows["page"][ids]).sum())
                seen += len(ids)
                if steps == 1 or steps % 500 == 0 or j + 1 == len(batches):
                    data = stats.cpu().numpy()
                    assert np.isfinite(data).all()
                    obs = lens.limits(t, run)
                    row = dict(
                        epoch=number,
                        step=steps,
                        requests=seen,
                        lr=rate,
                        kl=float(data[3].sum() / data[0].sum()),
                        nats=float(data[1].sum() / data[0].sum()),
                        exact=int(data[2].sum()),
                        examples=int(data[0].sum()),
                        peak=obs["allocated"],
                        elapsed=perf_counter() - clock,
                    )
                    print(
                        "progress",
                        steps,
                        round(row["nats"], 5),
                        row["exact"],
                        row["examples"],
                        round(row["elapsed"], 2),
                        row["peak"],
                        flush=True,
                    )
                    trace.append(row)
            assert data[0].tolist() == [57820, 9622 * 3]
            peak = norms.max().item()
            assert isfinite(peak)
            epochs.append(
                dict(
                    epoch=number,
                    batches=len(batches),
                    order=order[number - 1],
                    observations=data[0].astype(int).tolist(),
                    kl=(data[3] / data[0]).tolist(),
                    nats=(data[1] / data[0]).tolist(),
                    exact=data[2].astype(int).tolist(),
                    max_norm=peak,
                    clipped=int((norms > 1).sum()),
                    cells=nsites,
                    seconds=perf_counter() - d0,
                )
            )
        torch.cuda.synchronize()
        elapsed = perf_counter() - clock
        energy_after = lens.energy(run.gpus)
        auxiliary_check = check_transfer(net, training, bank)
        state = tensors(net.student)
        assert all("head" not in k and "mass" not in k for k in state)
        assert all(torch.isfinite(p).all() for p in state.values())
        delta = {k: int((v != orig[k]).sum()) for k, v in state.items()}
        assert sum(delta.values()) and seen == 433430 and steps == total and record(arm, pin) == contract
        save_file(state, str(tmp))
        restored = load_file(str(tmp))
        assert set(restored) == set(state) and all(torch.equal(v, restored[k]) for k, v in state.items())
        net.student.load_state_dict(restored, strict=True)
        cost = lens.limits(t, run)
        tmp.rename(file)
        card = dict(
            version="glyphs/1",
            teacher_parameters=COUNT[arm] * 128,
            file_bytes=file.stat().st_size,
            positions_verified=10,
            auxiliary_check=auxiliary_check,
            **contract,
            file=str(file),
            evidence=evidence,
            weights=sha(file),
            start=digest(orig),
            terminal=digest(state),
            delta=delta,
            dimensions=net.student.dimensions(),
            seed=loader.SEED,
            epochs=epochs,
            updates=steps,
            requests=seen,
            sites=sum(e["cells"] for e in epochs),
            cache_positions=training.cut,
            setup=init,
            seconds=elapsed,
            trace=trace,
            energy_before=energy_before,
            energy_after=energy_after,
            cost=cost,
            precision="bf16 CUDA autocast, FP32 weights, endpoints in FP32 after contraction",
            versions=dict(torch=str(torch.__version__), numpy=str(np.__version__)),
        )
        write(path, card)
        print("terminal", arm, sha(path), card["weights"], cost, flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
