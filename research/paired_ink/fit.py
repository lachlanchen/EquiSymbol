"""Train only the question encoder on anonymous instructions. No document access."""

import math
from time import perf_counter
import sys
import numpy as np
from safetensors.torch import load, save
import torch
from . import data
from .data import c, d, model, lessons

WEIGHTS = d.E / "question.safetensors"
LOG = d.E / "fit.jsonl.gz"
FIT = d.E / "fit.json"
EPOCHS = 10
BATCH = 128
WARM = 192


def rate(step, steps):
    if not 1 <= step <= steps or steps <= WARM:
        raise ValueError("Invalid learning rate step")
    if step <= WARM:
        return 0.002 * step / WARM
    return 0.0002 + 0.0009 * (1 + math.cos(math.pi * (step - WARM) / (steps - WARM)))


def batch(n, rng, epochs=EPOCHS, size=BATCH):
    if not n or n % size:
        raise ValueError("Use complete batches")
    for e in range(epochs):
        idx = rng.permutation(n).reshape(-1, size)
        for j, row in enumerate(idx, 1):
            yield e + 1, e * len(idx) + j, row


def restore(network):
    return {
        k: v.detach().cpu().contiguous().clone()
        for k, v in network.state_dict().items()
    }


def manual(outputs, y):
    # Scalar check from each complete question, independent of the optimized reduction.
    scope, units, reverse, site = [x.detach().double().cpu().numpy() for x in outputs]
    expected = y.detach().cpu().tolist()
    location = []
    kinds = []
    inversion = []
    for i, (s, k, r) in enumerate(expected):
        location.append(
            math.log(math.fsum(math.exp(t - scope[i, s]) for t in scope[i]))
        )
        kinds.append(-math.log(max(1e-25, units[i, k])))
        if k >= 3:
            inversion.append(float(np.logaddexp(0, (-1 if r else 1) * reverse[i])))
    assert np.isfinite(site).all() and (site >= 0).all()
    assert np.allclose(site.sum(1), 1, atol=2e-6, rtol=0)
    assert np.allclose(units.sum(1), 1, atol=3e-6, rtol=0)
    return math.fsum(location + kinds) / len(y) + 0.25 * math.fsum(inversion) / max(
        1, len(inversion)
    )


def train(seal):
    start = c.start()
    if any(p.exists() for p in (WEIGHTS, LOG, FIT)):
        raise FileExistsError(FIT)
    assert len(torch.cuda.get_device_name(0)) > 0 and torch.cuda.device_count() == 1
    assert "4090" in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    torch.manual_seed(lessons.SEED)
    rng = np.random.Generator(np.random.PCG64(lessons.SEED))
    info = data.source(seal)
    bindings = {str(data.SEALED): seal, **c.pins([d.R / "fit.py", data.HEAD])}
    stats = info["exercises"]
    with np.load(c.check(data.DATA, stats["data"]), allow_pickle=False) as packed:
        tiles = torch.from_numpy(packed["bank"]).cuda()
        lengths = torch.from_numpy(packed["lengths"]).long().cuda()
        look = torch.from_numpy(packed["indices"]).long().cuda()
        y = torch.from_numpy(packed["targets"]).long().cuda()
    n = len(y)
    assert n == stats["n"] == lessons.COUNT
    steps = n * EPOCHS // BATCH
    net = model.Question()
    count = sum(p.numel() for p in net.parameters())
    assert 0 < count <= 200000 and all(p.requires_grad for p in net.parameters())
    initial = c.digest(save(restore(net)))
    net = net.cuda().train()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.01, foreach=True
    )
    torch.cuda.synchronize()
    start_fit = perf_counter()
    tally = []
    checks = []
    for epoch, step, group in batch(n, rng):
        ids = torch.as_tensor(group, device="cuda")
        widths = lengths[ids]
        span = int(widths.max())
        x = tiles[look[ids, :span]]
        target = y[ids]
        lr = rate(step, steps)
        for p in optimizer.param_groups:
            p["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        out = net(x, widths)
        loss = model.loss(out, *target.T)
        if step in (1, steps // 2, steps):
            ref = manual(out, target)
            diff = abs(ref - float(loss.detach()))
            assert diff < 2e-5
            checks.append(dict(step=step, scalar=ref, error=diff))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1, error_if_nonfinite=True
        )
        optimizer.step()
        with torch.no_grad():
            matches = (out[0].argmax(1) == target[:, 0]) & (
                out[1].argmax(1) == target[:, 1]
            )
            tally.append(
                dict(
                    step=step,
                    epoch=epoch,
                    lr=lr,
                    items=c.digest(group.astype("<i8").tobytes()),
                    correct=int(matches.sum()),
                    loss=float(loss.detach()),
                    norm=float(norm),
                    seconds=perf_counter() - start_fit,
                )
            )
        assert torch.cuda.max_memory_allocated() < 8 << 30
        if step == 1 or step % 96 == 0:
            print(
                "order",
                step,
                steps,
                round(tally[-1]["loss"], 5),
                tally[-1]["correct"],
                round(tally[-1]["seconds"], 1),
                flush=True,
            )
    torch.cuda.synchronize()
    elapsed = perf_counter() - start_fit
    state = restore(net)
    assert all(torch.isfinite(v).all() for v in state.values())
    raw = save(state)
    assert initial != c.digest(raw)
    # Retain a byte-identical final state even if a hardware check aborts.
    backup = d.W / "restore_check"
    backup.mkdir(exist_ok=False)
    c.install(backup / "last.safetensors", lambda f: f.write(raw))
    c.rows(backup / "updates.jsonl.gz", tally)
    final = model.Question().eval()
    final.load_state_dict(load(raw), strict=True)
    with torch.inference_mode():
        z = net.eval()(x[:8], widths[:8])
        test = final(x[:8].cpu(), widths[:8].cpu())
        diff = [float((a.cpu() - b).abs().max()) for a, b in zip(z, test, strict=True)]
        ordinary = diff
        accelerated = dict(
            cudnn=torch.backends.cudnn.allow_tf32,
            matmul=torch.backends.cuda.matmul.allow_tf32,
        )
        # The parameters are already on the CPU. Require the same absolute
        # tolerance across devices using full float32 arithmetic.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        strict = net(x[:8], widths[:8])
        diff = [
            float((a.cpu() - b).abs().max()) for a, b in zip(strict, test, strict=True)
        ]
        print("restore differences", accelerated, ordinary, diff, flush=True)
        assert max(diff) < 0.001
        assert all(
            torch.equal(a.cpu().argmax(1), b.argmax(1))
            for a, b in zip(strict[:2], test[:2], strict=True)
        )
    assert len(tally) == steps
    c.verify(bindings)
    data.source(seal)
    meta = dict(
        bindings=bindings,
        source=seal,
        steps=steps,
        epochs=EPOCHS,
        examples=n * EPOCHS,
        last_online=sum(t["correct"] for t in tally if t["epoch"] == EPOCHS),
        first_online=sum(t["correct"] for t in tally if t["epoch"] == 1),
        initial=initial,
        parameters=count,
        checks=checks,
        restore_differences=diff,
        default_differences=ordinary,
        original_precision=accelerated,
        previous_attempt=dict(
            invocation="3506707c24e249b1bba7660a69880758",
            log="d4454c08975760a44deb51efdc738edf671e46b2c0dba69c8a3181c3d9c7f46b",
            source="066df7fe638c6cd294c622ef35797c3f83df700c7be0b5a2c27a70ceac7bbc6b",
            steps=3840,
            status="restore assertion before save",
        ),
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        peak=torch.cuda.max_memory_allocated(),
        seconds=elapsed,
        bytes=len(raw),
        weights=c.install(WEIGHTS, lambda f: f.write(raw)),
        updates=c.rows(LOG, tally),
        cost=c.cost(start),
    )
    print("fit", c.save(FIT, meta), meta)


if __name__ == "__main__":
    train(*sys.argv[1:])
