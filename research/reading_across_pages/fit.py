"""A single symmetric softmax over competing document pairs, no language labels."""

from hashlib import sha256
import math
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file

from equisymbol import evidence_pair as m
from research.pooled_reader import train
from research.stream_legend import read, sha, write

from . import features as f

BATCH = 256
EPOCHS = 24
ARMS = ("individual", "linked")
CODE = (
    "research/reading_across_pages/fit.py",
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
    "research/answer_prediction/train.py",
)
RECIPE = dict(
    batch=BATCH,
    epochs=EPOCHS,
    seed=f.SEED,
    lr=0.002,
    low=0.0001,
    warmup=0.05,
    wd=0.02,
    betas=[0.9, 0.98],
)


def target(arm):
    if arm not in ARMS:
        raise ValueError("Unknown evidence model")
    return f.data.PUB / (arm + ".json"), f.data.PRIVATE / (arm + ".safetensors")


def rate(i, total):
    u = i / total
    if u <= RECIPE["warmup"]:
        return RECIPE["lr"] * u / RECIPE["warmup"]
    t = (u - RECIPE["warmup"]) / (1 - RECIPE["warmup"])
    return RECIPE["low"] + 0.5 * (RECIPE["lr"] - RECIPE["low"]) * (1 + math.cos(math.pi * t))


def current(model):
    h = sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode() + b"\0")
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def contract(features):
    return dict(
        procedure=f.EXPECTED,
        features=features,
        recipe=RECIPE,
        parameters=m.PARAMETERS,
        code={k: sha(k) for k in CODE},
        torch=str(torch.__version__),
    )


def verify(arm, pin):
    path, weights = target(arm)
    if not __debug__ or not pin or sha(path) != pin:
        raise ValueError("Authenticate fit")
    z = read(path)
    assert z["arm"] == arm and z["weight"] == sha(weights)
    assert z["binding"] == contract(z["binding"]["features"])
    assert len(z["records"]) == EPOCHS
    assert z["steps"] == math.ceil(z["examples"] / BATCH) * EPOCHS
    return z


def step(model, x, y, individual):
    n = x.size(1)
    count, first, second = y.unbind(1)
    logits = m.masked(model(x, individual), count)
    target = first * n + second
    loss = torch.nn.functional.cross_entropy(logits, target)
    return loss, (logits.detach().argmax(1) == target).sum()


def fit(arm, meta, first, device, out):
    torch.manual_seed(f.SEED)
    torch.set_float32_matmul_precision("highest")
    rng = np.random.Generator(np.random.PCG64(f.SEED))
    model = m.PairIndex().to(device)
    initial = current(model)
    if first is not None and first["initial"] != initial:
        raise ValueError("Initial state mismatch")
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0, weight_decay=RECIPE["wd"], betas=tuple(RECIPE["betas"]), fused=True
    )
    x = torch.from_numpy(np.load(f.DIR / f.FILES[0], mmap_mode="c", allow_pickle=False)).to(device)
    y = torch.from_numpy(np.load(f.DIR / f.FILES[1], allow_pickle=False)).to(device, dtype=torch.int64)
    n, width = x.size(0), x.size(1)
    assert list(x.shape) == meta["shape"] and y.shape == (n, 3)
    size = math.ceil(n / BATCH) * EPOCHS
    t = 0
    records = []
    individual = arm == "individual"
    for epoch in range(EPOCHS):
        torch.cuda.synchronize()
        start = perf_counter()
        perm = rng.permutation(n)
        order = sha256(perm.astype("<i8").tobytes()).hexdigest()
        if first is not None and first["records"][epoch]["order"] != order:
            raise ValueError("Nonmatching presentations")
        stats = torch.zeros(3, dtype=torch.float64, device=device)
        for ids in torch.as_tensor(perm, device=device).split(BATCH):
            t += 1
            opt.param_groups[0]["lr"] = rate(t, size)
            opt.zero_grad(set_to_none=True)
            loss, hit = step(model, x.index_select(0, ids), y.index_select(0, ids), individual)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            stats[0] += loss.detach().double() * len(ids)
            stats[1] += hit
            stats[2] = torch.maximum(stats[2], norm.double())
        cost, hits, peak = stats.tolist()
        assert math.isfinite(cost) and math.isfinite(peak)
        rec = dict(
            epoch=epoch + 1,
            order=order,
            nll=cost / n,
            correct=int(hits),
            maximum_gradient=peak,
            seconds=perf_counter() - start,
        )
        records.append(rec)
        if (epoch + 1) % 4 == 0:
            print(
                "exposure",
                arm,
                t,
                int(hits),
                n,
                round(cost / n, 5),
                round(rec["seconds"], 2),
                flush=True,
            )
    assert t == size
    terminal = current(model)
    assert terminal != initial and all(torch.isfinite(p).all() for p in model.parameters())
    save_file(model.cpu().eval().state_dict(), str(out))
    weight = sha(out)
    restored = m.Selector.load(out, mode=arm, checksum=weight)
    assert current(restored.net) == terminal
    return dict(
        initial=initial,
        terminal=terminal,
        records=records,
        steps=t,
        examples=n,
        max_articles=width,
        weight=weight,
        bytes=out.stat().st_size,
    )


def main(features, arm, comparison=None):
    start = perf_counter()
    f.data.src.bounds(20, True)
    dest, out = target(arm)
    if dest.exists() or out.exists() or (arm == "linked") != (comparison is not None):
        raise ValueError("Use the recorded order and preserve terminal fits")
    b = contract(features)
    meta = f.verify(features)
    control = verify("individual", comparison) if comparison else None
    if control and control["binding"] != b:
        raise ValueError("Unmatched controls")
    with train.job(0.74) as gpu:
        assert gpu.world == 1
        before = train.energy(gpu.gpus)
        result = fit(arm, meta, control, gpu.device, out)
        after = train.energy(gpu.gpus)
        assert b == contract(features)
        costs = train.original.guard(start)
        assert costs["wall_seconds"] < 5400
        write(
            dest,
            dict(
                binding=b, arm=arm, control=comparison, **result, cost=costs, before=before, after=after
            ),
        )
    verify(arm, sha(dest))
    print("terminal", sha(dest), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
