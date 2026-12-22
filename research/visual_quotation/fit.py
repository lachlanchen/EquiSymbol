"""Optimise optical detection and the globally normalised interval on all teaching cases."""

from pathlib import Path
import sys
import math
from time import perf_counter
import torch
import numpy as np
from torch.nn import functional as F
from safetensors.torch import save, load
from equisymbol.visual_dialogue import visual_subject as net
from research.reading_field import study as gpu
from research.glyph_reentry.train import shadow, fingerprint
from . import prepare, study as s
from .study import c

EPOCHS = 20
BATCH = 64
STEPS = prepare.N // BATCH * EPOCHS
TEST = 16
EMA = 0.996
MAX_LR = 0.002
OUT = s.MODEL / "subject.safetensors"
REPORT = (
    "loss",
    "gradient",
    "centres",
    "offset",
    "glyph",
    "interval",
    "membership",
    "letters_right",
    "span_right",
    "precision",
    "recall",
)


def rate(i):
    if i <= STEPS * 0.05:
        return MAX_LR * i / (STEPS * 0.05)
    return MAX_LR * (
        0.03 + 0.97 * (0.5 + 0.5 * math.cos(math.pi * (i / STEPS - 0.05) / 0.95))
    )


def schedule():
    rng = np.random.default_rng(s.SEED)
    return (
        np.stack([rng.permutation(prepare.N) for _ in range(EPOCHS)])
        .astype("<i8")
        .reshape(-1, BATCH)
    )


def terms(model, frames, cells, spans):
    """The role loss includes every possible nonempty contiguous title."""
    n = cells.shape[1]
    first, last, lengths = spans.long().unbind(1)
    t = torch.arange(n, device=frames.device)
    valid = t[None, :] < lengths[:, None]
    atomic = (t[None, :] >= first[:, None]) & (t[None, :] <= last[:, None])
    x = cells[..., 0] / net.SIZE_X
    y = cells[..., 1] / net.SIZE_Y
    ids = y.long() * net.COLS + x.long()
    expected = torch.stack((x.frac() - 0.5, y.frac() - 0.5), -1)
    targets = cells[..., 2].long()
    det, letters, delta, a, b, h = model(frames, ids, valid)

    def mean(ary):
        return ary.masked_fill(~valid, 0.0).sum() / valid.sum()

    on = det.gather(1, ids)
    positive = F.softplus(-on) * torch.sigmoid(-on).square()
    negative = F.softplus(det) * torch.sigmoid(det).square()
    centres = mean(positive - negative.gather(1, ids)) + negative.sum() / valid.sum()
    offset = mean((delta - expected).square().sum(-1))
    glyph = mean(F.cross_entropy(letters.transpose(1, 2), targets, reduction="none"))
    A, B = net.factors(a, b, h)
    mask = (t[:, None] <= t[None, :])[None, :, :] & valid[:, None, :]
    scores = (A[:, :, None] + B[:, None, :]).masked_fill(~mask, -torch.inf).flatten(1)
    correct = first * n + last
    interval = F.cross_entropy(scores, correct)
    m = F.binary_cross_entropy_with_logits(h, atomic.float(), reduction="none")
    loc = 0.5 * (mean(m) + (m * atomic).sum() / atomic.sum())
    loss = 2 * centres + offset + glyph + 0.55 * interval + loc
    with torch.no_grad():
        true = (on > 0) & valid
        perf = [
            mean((letters.argmax(-1) == targets).float()),
            (scores.argmax(1) == correct).float().mean(),
            true.sum() / (det > 0).sum().clamp(min=1),
            true.sum() / valid.sum(),
        ]
        return loss, torch.stack([centres, offset, glyph, interval, loc, *perf])


def run(assets, device, trial):
    torch.manual_seed(s.SEED)
    arrays = [torch.as_tensor(a, device=device) for a in assets]
    model = net.Locator()
    initial = fingerprint(model.state_dict())
    model.to(device=device, memory_format=torch.channels_last).train()
    n = sum(p.numel() for p in model.parameters())
    assert n == 1712478
    update, get = shadow(model, EMA)
    path = schedule()
    assert len(path) == STEPS == 15360
    steps = TEST if trial else STEPS
    orders = torch.as_tensor(path[:steps], device=device)
    rates = torch.tensor([rate(i + 1) for i in range(steps)], device=device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=rates[0],
        fused=True,
        capturable=True,
        betas=(0.9, 0.98),
        weight_decay=0.02,
    )
    t = perf_counter()
    total = torch.zeros(len(REPORT), device=device, dtype=torch.float64)
    begin = 0
    records = []
    for j in range(steps):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rates[j]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, stats = terms(model, *(a.index_select(0, orders[j]) for a in arrays))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        update()
        total.add_(
            torch.cat((loss.detach()[None], grad.detach()[None], stats)).double()
        )
        if j in (0, 3) or (j + 1) % 256 == 0 or j + 1 == steps:
            sums = (total / (j + 1 - begin)).tolist()
            if not all(map(math.isfinite, sums)):
                raise ArithmeticError("Nonfinite loss")
            records.append(
                dict(
                    first=begin + 1,
                    last=j + 1,
                    seconds=perf_counter() - t,
                    means=dict(zip(REPORT, sums, strict=True)),
                )
            )
            print(
                "fit",
                j + 1,
                round(sums[0], 4),
                *[round(v, 3) for v in sums[-4:]],
                round(records[-1]["seconds"], 2),
                flush=True,
            )
            total.zero_()
            begin = j + 1
    torch.cuda.synchronize()
    seconds = perf_counter() - t
    weights = get()
    assert all(torch.isfinite(z).all() for z in weights.values())
    w = save(weights)
    end = fingerprint(weights)
    restored = net.Locator()
    restored.load_state_dict(load(w))
    assert fingerprint(restored.state_dict()) == end
    return w, dict(
        initializer=initial,
        order=c.digest(path.tobytes()),
        steps=steps,
        total_steps=STEPS,
        seed=s.SEED,
        batch=BATCH,
        exposures=steps * BATCH,
        parameters=n,
        lr=MAX_LR,
        ema=EMA,
        final=end,
        seconds=seconds,
        progress=records,
        precision="BF16 autocast, fp32 optimizer and weights",
    )


def main(phase, material, panel, trial=None):
    if phase not in ("trial", "fit") or (phase == "fit") != bool(trial):
        raise ValueError("Specify the independent trial digest for the terminal fit")
    t = s.start(phase)
    data, x = s.read("prepare", material)
    roster, y = s.read("panel", panel)
    assert roster["qualified"] and data["examples"] == 49152
    # The panel is bound for chronology. No panel file enters the network.
    b = (
        x
        | y
        | s.bind(
            s.R / "fit.py",
            Path("research/reading_field/study.py"),
            Path("research/glyph_reentry/train.py"),
        )
    )
    if trial:
        smoke, pins = s.read("trial", trial)
        assert smoke["steps"] == TEST and smoke["discarded"] and smoke["bindings"] == b
        b |= pins
        if OUT.exists():
            raise FileExistsError(OUT)
    arrays = prepare.read_material(data)
    cost = {}
    with gpu.device(cost) as device:
        payload, doc = run(arrays, device, not trial)
    if trial:
        for key in (
            "seed",
            "initializer",
            "parameters",
            "batch",
            "order",
            "total_steps",
        ):
            assert smoke[key] == doc[key]
        assert doc["steps"] == STEPS
        c.verify(b)
        c.install(OUT, lambda f: f.write(payload))
        OUT.chmod(0o644)
        c.check(OUT, c.digest(payload))
    s.end(
        phase,
        t,
        b,
        trial=trial,
        prepare=material,
        panel=panel,
        discarded=not trial,
        weights=c.digest(payload),
        bytes=len(payload),
        gpu=cost,
        **doc,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
