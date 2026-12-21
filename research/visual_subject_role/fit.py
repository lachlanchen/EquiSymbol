"""Matched local and page readers. Terminal weights only."""

import sys
import math
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save, load_file
from equisymbol.visual_dialogue import subject_role as model
from research.visual_focus.fit import PhotoBatch
from research.reading_field import study as gpu
from . import train, study as s
from .study import c

EPOCHS = 12
GROUPS = 8
STEPS = EPOCHS * s.SETS // GROUPS


def rate(step):
    if not 1 <= step <= STEPS:
        raise ValueError("Outside schedule")
    if step <= 768:
        return 0.0015 * (step / 768)
    return 0.00005 + 0.00145 * 0.5 * (
        1 + math.cos(math.pi * (step - 768) / (STEPS - 768))
    )


def indices(rng):
    return rng.permutation(s.SETS).reshape(-1, GROUPS)


def expand(groups):
    return (4 * groups[:, None] + np.arange(4)).flatten()


def snapshot(net):
    return {
        k: v.detach().cpu().contiguous().clone() for k, v in net.state_dict().items()
    }


def bytes_digest(state):
    import hashlib

    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def learn(data, name, device, probe=False):
    rng = np.random.default_rng(s.SEED)
    torch.manual_seed(s.SEED)
    net = model.network(name)
    n = sum(p.numel() for p in net.parameters())
    init = bytes_digest(snapshot(net))
    net = net.to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=rate(1),
        betas=(0.9, 0.999),
        eps=1.0e-8,
        weight_decay=0.01,
        fused=True,
    )
    import hashlib

    order = hashlib.sha256()
    records = []
    torch.cuda.synchronize()
    start = gpu.NOW()
    for epoch in range(EPOCHS):
        for batch in indices(rng):
            ids = expand(batch)
            order.update(ids.astype("<i8").tobytes())
            pixels, wh, targets = data.draw(ids, rng, device)
            step = len(records) + 1
            lr = rate(step)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, d = net(pixels, wh)
            loss, site, hard, shift = model.objective(
                name, z, d, targets, pixels.size(-1) // 4
            )
            loss.backward()
            if step == 1:
                if not all(p.grad is not None for p in net.parameters()):
                    raise RuntimeError("Omitted gradient")
            g = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            opt.step()
            vals = torch.stack((loss.detach(), site, hard, shift, g)).tolist()
            if not all(map(math.isfinite, vals)):
                raise ArithmeticError("Nonfinite loss")
            records.append(
                dict(
                    step=step,
                    epoch=epoch,
                    objective=vals[0],
                    location=vals[1],
                    group=vals[2],
                    shift=vals[3],
                    norm=vals[4],
                    lr=lr,
                )
            )
            if probe and len(records) == 8:
                break
        print(
            name,
            epoch + 1,
            len(records),
            round(np.mean([r["objective"] for r in records[-128:]]), 6),
            round(gpu.NOW() - start, 2),
            flush=True,
        )
        if probe:
            break
    torch.cuda.synchronize()
    st = snapshot(net)
    delta = gpu.NOW() - start
    assert len(records) == (8 if probe else STEPS)
    assert all(v.isfinite().all() for v in st.values()) and bytes_digest(st) != init
    receipt = dict(
        initial=init,
        steps=len(records),
        parameters=n,
        final=bytes_digest(st),
        order=order.hexdigest(),
        seconds=delta,
        first=records[0],
        last=records[-1],
    )
    return st, records, receipt


def main(stage, pin, trial=None):
    if stage not in (*s.FITS, "trial"):
        raise ValueError("Unknown fit")
    t = s.begin(stage, True)
    info, b = s.read("train", pin)
    b.update(
        s.bind(
            Path(__file__).relative_to(Path.cwd()),
            s.M / "subject_role.py",
            "research/visual_focus/fit.py",
            "research/reading_field/study.py",
            "research/follow_ink/machine.py",
            "research/stream_runtime.py",
        )
    )
    data = PhotoBatch(c.check(train.DATA / train.FIELDS, info["files"][train.FIELDS]))
    assert info["sets"] == s.SETS and info["images"] == len(data.planes) == s.N
    assert not any(info["overlap"].values()) and s.N == 32 * STEPS // EPOCHS
    details = {}
    if stage == "trial":
        assert trial is None
        with gpu.device(details) as device:
            probe = {}
            for k in s.FITS:
                state, _, probe[k] = learn(data, k, device, True)
                net = model.network(k)
                net.load_state_dict(state, strict=True)
                assert bytes_digest(snapshot(net)) == probe[k]["final"]
                del state, net
        assert probe["group"]["initial"] == probe["global"]["initial"]
        assert len(set(v["order"] for v in probe.values())) == 1
        s.publish(stage, t, b, seed=s.SEED, train=pin, probe=probe, gpu=details)
        return
    pre, f = s.read("trial", trial)
    assert pre["train"] == pin and pre["bindings"] == b
    b.update(f)
    output = s.weight(stage)
    log = s.A / (stage + ".jsonl.gz")
    if output.exists() or log.exists():
        raise FileExistsError(stage)
    with gpu.device(details) as device:
        state, rows, record = learn(data, stage, device)
    assert record["initial"] == pre["probe"][stage]["initial"]
    sha = c.install(output, lambda fd: fd.write(save(state)))
    output.chmod(0o644)
    net = model.network(stage)
    net.load_state_dict(load_file(c.check(output, sha)), strict=True)
    assert bytes_digest(snapshot(net)) == record["final"]
    updates = c.rows(log, rows)
    log.chmod(0o644)
    s.publish(
        stage,
        t,
        b,
        seed=s.SEED,
        train=pin,
        trial=trial,
        weights=sha,
        bytes=output.stat().st_size,
        updates=updates,
        gpu=details,
        epochs=EPOCHS,
        images=s.N,
        presentations=s.N * EPOCHS,
        **record,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
