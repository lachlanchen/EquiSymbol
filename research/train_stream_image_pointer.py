"""Fit one image interval selector. All training data stay on the workstation."""

from __future__ import annotations

from hashlib import sha256
from math import isfinite
from time import perf_counter
import sys

import torch
import numpy as np
from safetensors.torch import load_file, save_file

from radial.stream_image_pointer import Pointer, marginal, WIDTHS
from research import stream_pointer_batches as loader
from research.stream_legend import sha, read, write

lens = loader.struct.lens
FILES = (
    "research/train_stream_image_pointer.py",
    "research/stream_pointer_batches.py",
    "radial/stream_image_pointer.py",
    "radial/stream_pointer_vision.py",
    "radial/stream_pointer_attention.py",
    "radial/stream_language.py",
    "radial/stream_selection_input.py",
    loader.struct.MODULE,
    loader.heads.HERE,
    lens.HERE,
    lens.METHOD,
    lens.data.DESIGN,
)
MATERIAL = "882d47b869e65b3fea0b9deae3461406b47b6d1a2e960ab779af89516c462f33"
NAMES = tuple(WIDTHS)


def paths(arm):
    if arm not in NAMES:
        raise ValueError("Unknown observation arm")
    return lens.data.OUT / f"fit-{arm}.json", lens.data.HERE / f"{arm}.safetensors"


def record(arm, observation, structure, heads=None):
    paths(arm)
    if not __debug__ or sha(lens.METHOD) != lens.PROTOCOL or sha(lens.data.DESIGN) != lens.data.RULE:
        raise ValueError("Require the fixed training plan")
    if (arm == "image") != (heads is None):
        raise ValueError("Supply only the attention observations of this arm")
    refs = {lens.data.SOURCE: MATERIAL, lens.SENSOR: observation, loader.struct.OUT: structure}
    if heads is not None:
        refs[loader.heads.files(arm)[1]] = heads
    if not all(expected and sha(p) == expected for p, expected in refs.items()):
        raise ValueError("Missing or changed feature receipt")
    return dict(
        arm=arm, bindings={str(f): sha(f) for f in FILES}, inputs={str(k): v for k, v in refs.items()}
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
    r = record(arm, *info["evidence"])
    assert r == {k: info[k] for k in r}
    return info


def parameters(net, gpu):
    active = [p for p in net.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [
            dict(params=[p for p in active if p.ndim >= 2], weight_decay=0.01),
            dict(params=[p for p in active if p.ndim < 2], weight_decay=0.0),
        ],
        lr=6.0e-4,
        betas=(0.9, 0.98),
        fused=gpu,
    )


def update(net, bank, optimizer, page, labels, rate):
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", enabled=bank.is_cuda, dtype=torch.bfloat16):
        logits = net(page, bank)
    losses = marginal(logits, labels)
    cost = losses.mean()
    cost.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        exact = (logits.argmax(dim=1, keepdim=True) == labels).any(dim=1)
        return losses.detach(), exact, norm


def tensors(net):
    return {k: v.detach().cpu().clone().contiguous() for k, v in net.state_dict().items()}


def digest(state):
    h = sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode() + b"\0")
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def checks(arm, observation, structure, heads):
    o = lens.validate(observation)
    assert o["material"] == MATERIAL
    s = loader.struct.checked(structure)
    assert s["sensor"] == observation and s["cells"] == o["observations"] == 44346941
    if heads is not None:
        a = loader.heads.checked(arm, heads, observation)
        assert a["positions"] == s["cells"] and a["material"] == MATERIAL


def train(arm, observation, structure, heads=None):
    t = perf_counter()
    lens.numerical()
    torch.set_num_threads(1)
    evidence = [observation, structure, heads]
    path, file = paths(arm)
    tmp = file.with_suffix(".partial")
    if any(p.exists() for p in [path, file, tmp]):
        raise FileExistsError("Keep earlier states and receipts")
    contract = record(arm, *evidence)
    checks(arm, *evidence)
    print("verified", arm, round(perf_counter() - t, 2), flush=True)
    with lens.job(0.826) as run:
        energy_before = lens.energy(run.gpus)
        device = run.device
        training = loader.Measurements.load(arm, device)
        bank = torch.from_numpy(lens.load()[0]).to(device)
        rows = training.rows
        assert len(rows) == 67442 and bank.shape == (10832, 384) and bank.dtype == torch.float16
        schedule = loader.plans(rows)
        order = [loader.fingerprint(v) for v in schedule]
        total = sum(map(len, schedule))
        assert total == 13575
        torch.manual_seed(loader.SEED)
        net = Pointer(arm)
        orig = tensors(net)
        net.to(device).train()
        optimizer = parameters(net, True)
        steps = 0
        seen = 0
        trace = []
        epochs = []
        torch.cuda.synchronize()
        init = perf_counter() - t
        print("ready", arm, total, net.dimensions(), training.cut, round(init, 1), flush=True)
        clock = perf_counter()
        for number, batches in enumerate(schedule, 1):
            d0 = perf_counter()
            stats = torch.zeros((3, 2), device=device, dtype=torch.float64)
            norms = torch.zeros((len(batches),), device=device)
            nsites = 0
            for j, (n, ids) in enumerate(batches):
                page, truth = training.batch(n, ids)
                steps += 1
                rate = loader.learning_rate(steps, total)
                losses, hits, norm = update(net, bank, optimizer, page, truth, rate)
                norms[j] = norm
                lang = torch.as_tensor(np.array(rows["task"][ids], dtype=np.int64), device=device)
                for i, mask in enumerate((lang == 0, lang == 1)):
                    stats[0, i] += mask.sum()
                    stats[1, i] += (losses.double() * mask).sum()
                    stats[2, i] += (hits & mask).sum()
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
        state = tensors(net)
        assert all(torch.isfinite(p).all() for p in state.values())
        delta = {k: int((v != orig[k]).sum()) for k, v in state.items()}
        assert (
            sum(delta.values())
            and seen == 433430
            and steps == total
            and record(arm, *evidence) == contract
        )
        save_file(state, str(tmp))
        restored = load_file(str(tmp))
        assert set(restored) == set(state) and all(torch.equal(v, restored[k]) for k, v in state.items())
        net.load_state_dict(restored, strict=True)
        cost = lens.limits(t, run)
        tmp.rename(file)
        card = dict(
            version="point/1",
            **contract,
            file=str(file),
            evidence=evidence,
            weights=sha(file),
            start=digest(orig),
            terminal=digest(state),
            delta=delta,
            dimensions=net.dimensions(),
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
