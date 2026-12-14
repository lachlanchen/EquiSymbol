"""Train exactly the last-pass shared camera. No dictionary or evaluation labels."""

from __future__ import annotations
from math import cos, pi
import os
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_run_camera import Runs, Reader, rank_cutoff, PRIOR, WEIGHT, S, H, W, ORDER
from research import prepare_stream_run_camera as material
from research.stream_runtime import job
from research.stream_legend import write, read, sha
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy

OUT = material.enrol.PUB / "fit.json"
DIR = material.enrol.DIR
FROZEN = DIR / "camera.safetensors"
CAL = DIR / "cal.npz"
FILES = (
    "research/train_stream_run_camera.py",
    "radial/stream_run_camera.py",
    "tests/test_train_stream_run_camera.py",
    "research/stream_runtime.py",
    "research/stream_foreign_features.py",
    "research/train_stream_corpus.py",
)
EPOCHS = 16
BATCH = 256
SEED = material.SEED


def bind(pin):
    material.verified(pin)
    return dict(
        examples=pin,
        tests=material.SOURCES,
        rule=material.enrol.RULE,
        source={f: sha(f) for f in FILES},
        public=str(WEIGHT),
        seed=SEED,
    )


def arrays(mode, dev):
    n = material.SETS[mode]
    images = np.memmap(material.DIR / (mode + ".u8"), dtype=np.uint8, mode="c", shape=(n, 2, H, W))
    with np.load(material.DIR / (mode + ".npz"), allow_pickle=False) as data:
        c = data["labels"]
        a = data["ratios"]
        t = data["targets"]
        assert np.isfinite(a).all() and np.isfinite(t).all()
        assert c.min() == 0 and c.max() == 14 and c.shape == a.shape == (n,)
        assert t.shape == (n, ORDER) and (t >= 0).all() and (t < 1).all()
        assert np.array_equal(np.where(c > 0, (c - 1) % ORDER + 1, 0), (t > 0).sum(1))
        ok = np.diff(t, axis=-1) > 0
        assert np.array_equal(ok, t[:, 1:] > 0)
        return tuple(torch.from_numpy(v).to(dev) for v in (images, a, c.astype("i8"), t))


def loss(logit, grid, labels, targets):
    """Log likelihood of count and axis, plus a smoothed boundary loss per strip."""
    nll = F.cross_entropy(logit, labels)
    pred = Runs.positions(grid, labels)
    z = torch.arange(S, device=grid.device).float() + 0.5
    q = (-0.5 * ((targets[:, :, None] * S - z) / 0.76).square()).softmax(2)
    bits = -(q * pred.log_softmax(-1)).sum(-1)
    mask = targets > 0
    loc = ((bits * mask).sum(1) / mask.sum(1).clamp_min(1)).sum() / (labels > 0).sum().clamp_min(1)
    return nll + 1.6 * loc, nll, loc


def rate(index, total):
    warm = total // 20
    if index < warm:
        return 0.002 * (index + 1) / warm
    return 0.00004 + 0.00098 * (1 + cos(pi * (index - warm) / (total - warm - 1)))


@torch.inference_mode()
def validate(net, cal):
    net.eval()
    x, a, y, t = cal
    prediction = []
    for i in range(0, len(y), BATCH):
        z = slice(i, i + BATCH)
        logit, grid = net(x[z], a[z])
        probs = logit.softmax(1)
        p, j = probs[:, 1:].max(1)
        k = j + 1
        center = (Runs.positions(grid, k).argmax(2).float() + 0.5) / S
        prediction.append(torch.cat((p[:, None], k[:, None].float(), center), 1))
    raw = torch.cat(prediction)
    assert torch.isfinite(raw).all()
    p, k = raw[:, 0], raw[:, 1].long()
    cutoff = rank_cutoff(p[y == 0].cpu().numpy())
    accepted = p.double() > cutoff
    good = (y != 0) & (k == y) & accepted
    q = t[good]
    d = (raw[good, 2:] - q).abs()[q != 0]
    negative = int((y == 0).sum())
    report = dict(
        threshold=cutoff,
        minimum=PRIOR,
        total=len(y),
        negatives=negative,
        false_trigger=int((accepted & (y == 0)).sum()),
        accepted=int(accepted.sum()),
        positive_correct=int(good.sum()),
        positive_wrong=int(((k != y) & accepted & (y != 0)).sum()),
        mean_relative_boundary_error=float(d.mean()) if d.numel() else None,
    )
    assert report["false_trigger"] <= negative // 1000
    return report, raw.cpu().numpy()


def fit(train, dev):
    rng = torch.Generator(device=dev).manual_seed(SEED)
    model = Runs().to(dev, memory_format=torch.channels_last)
    count = sum(v.numel() for v in model.parameters())
    assert count < 350000
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02, fused=True)
    n = len(train[0])
    assert n == 131072 and n % BATCH == 0
    total = n * EPOCHS // BATCH
    step = 0
    rounds = []
    for epoch in range(EPOCHS):
        torch.cuda.synchronize()
        start = perf_counter()
        order = torch.randperm(n, generator=rng, device=dev)
        accum = torch.zeros(5, dtype=torch.float64, device=dev)
        model.train()
        for ids in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            x, a, y, t = (u.index_select(0, ids) for u in train)
            opt.param_groups[0]["lr"] = rate(step, total)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, grid = model(x, a)
            obj, cls, loc = loss(logits, grid, y, t)
            obj.backward()
            magnitude = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                accum += torch.stack([obj, cls, loc, (logits.argmax(1) == y).float().mean(), magnitude])
            step += 1
        torch.cuda.synchronize()
        assert torch.isfinite(accum).all()
        metrics = dict(
            zip(
                ["loss", "classification", "placement", "class_accuracy", "norm"],
                (accum / (n // BATCH)).tolist(),
                strict=True,
            )
        )
        metrics.update(
            epoch=epoch + 1,
            step=step,
            seconds=perf_counter() - start,
            order=material.sign.h(order.cpu().numpy().astype("<i4").tobytes()),
        )
        print(metrics, flush=True)
        rounds.append(metrics)
    assert step == total == 8192
    return model.eval(), dict(
        parameters=count,
        passes=EPOCHS,
        batch=BATCH,
        updates=step,
        presentations=n * EPOCHS,
        epochs=rounds,
    )


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Expected closed fit")
    record = read(OUT)
    assert record["bindings"] == bind(record["bindings"]["examples"])
    assert record["weights"] == sha(FROZEN) and record["cal"] == sha(CAL)
    net = Reader.open(FROZEN, record["weights"], record["calibration"]["threshold"])
    assert sum(p.numel() for p in net.network.parameters()) == record["training"]["parameters"]
    return record, net


def main(pin):
    if not __debug__ or any(f.exists() for f in (OUT, FROZEN, CAL)):
        raise ValueError("Preserve original state")
    with job(0.73) as owner:
        assert owner.gpus == (0,)
        start = perf_counter()
        admission = bind(pin)
        before = energy(owner.gpus)
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        model, log = fit(arrays("train", owner.device), owner.device)
        cal = arrays("cal", owner.device)
        report, raw = validate(model, cal)
        after = energy(owner.gpus)
        file = FROZEN.with_suffix(".tmp")
        tmp = CAL.with_name("temporary.npz")
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(file))
        np.savez(tmp, decision=raw)
        h = sha(file)
        deployed = Reader.open(file, h, report["threshold"], owner.device)
        # Recheck final features in the same memory format used for the validation.
        test = deployed.network.to(memory_format=torch.channels_last)
        stats, review = validate(test, cal)
        assert stats == report and np.array_equal(raw, review)
        cost = resources(start)
        assert not cost["swap"] and cost["cgroup_peak"] <= (12 << 30)
        assert cost["allocated"] <= (18 << 30) and cost["wall_seconds"] < 2700
        assert admission == bind(pin)
        file.rename(FROZEN)
        tmp.rename(CAL)
        write(
            OUT,
            dict(
                bindings=admission,
                invocation=os.environ["INVOCATION_ID"],
                training=log,
                calibration=report,
                weights=h,
                bytes=FROZEN.stat().st_size,
                cal=sha(CAL),
                energy=[before, after],
                cost=cost,
            ),
        )
        print(OUT, sha(OUT), report, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
