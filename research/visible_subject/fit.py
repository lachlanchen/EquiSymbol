"""Learn fixation from two-picture change targets, one picture at each forward pass."""

import math
import sys
import numpy as np
import torch
from safetensors.torch import load_file, save
from equisymbol.visual_dialogue import fovea
from research.visual_focus.fit import PhotoBatch
from research.reading_field import study as gpu
from . import study as s, companions
from .study import c

BATCH = 32
PASSES = 12
STEPS = s.N * 2 // BATCH * PASSES
WEIGHTS = s.MODEL / "point.safetensors"
LOG = s.A / "updates.jsonl.gz"


def rate(step):
    if not 1 <= step <= STEPS:
        raise ValueError("Invalid step")
    if step <= 512:
        return 0.002 * step / 512
    return (
        0.00005 + 0.00195 * (1 + math.cos(math.pi * (step - 512) / (STEPS - 512))) * 0.5
    )


def learn(data, device):
    def tick():
        torch.cuda.synchronize()
        return gpu.NOW()

    assert len(data.planes) == s.N * 2
    torch.manual_seed(s.SEED)
    rng = np.random.default_rng(s.SEED)
    model = fovea.PointNet().to(device=device, memory_format=torch.channels_last)
    params = sum(v.numel() for v in model.parameters())
    assert params == 749355
    optim = torch.optim.AdamW(
        model.parameters(), lr=rate(1), betas=(0.9, 0.99), weight_decay=0.02, fused=True
    )
    t = tick()
    rows = []
    for epoch in range(PASSES):
        order = rng.permutation(len(data.planes)).reshape(-1, BATCH)
        assert np.array_equal(np.sort(order.ravel()), np.arange(2 * s.N))
        for ids in order:
            step = len(rows) + 1
            pixel, wh, centres = data.draw(ids, rng, device)
            lr = rate(step)
            optim.param_groups[0]["lr"] = lr
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                scores, locations = model(pixel, wh)
            obj, cell, offset = fovea.loss(
                scores, locations, centres, pixel.size(-1) // 4
            )
            obj.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
            optim.step()
            values = torch.stack([obj.detach(), cell, offset, norm]).tolist()
            if not all(map(math.isfinite, values)):
                raise FloatingPointError(step)
            rows.append(
                dict(
                    step=step,
                    epoch=epoch,
                    loss=values[0],
                    cell=values[1],
                    distance=values[2],
                    norm=values[3],
                    lr=lr,
                    order=c.digest(ids.astype("<i8").tobytes()),
                )
            )
        print(
            "epoch",
            epoch + 1,
            len(rows),
            round(np.mean([x["loss"] for x in rows[-256:]]), 5),
            round(tick() - t, 2),
            flush=True,
        )
    assert len(rows) == STEPS
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    assert all(torch.isfinite(x).all().item() for x in state.values())
    runtime = tick() - t
    return state, rows, params, runtime


def main(source, companion, alphabet):
    t = s.begin("fit", True)
    a, bound = s.load("companions", companion)
    z, extra = s.load("alphabet", alphabet)
    enrollment, _ = s.load("sources", source)
    assert (
        enrollment["qualified"]
        and a["source"] == source
        and z["bindings"][str(s.path("sources"))] == source
    )
    assert a["pairs"] == s.N and a["varied_excluded"] == 0
    bound.update(extra)
    bound.update(
        c.pins(
            [
                s.R / "fit.py",
                "research/visual_focus/fit.py",
                "research/reading_field/study.py",
                "research/follow_ink/machine.py",
                "research/stream_runtime.py",
                c.M / "fovea.py",
                c.M / "spot_ink.py",
            ]
        )
    )
    for p in (WEIGHTS, LOG):
        if p.exists():
            raise FileExistsError(p)
    grid = companions.check(
        c.check(companions.FOLDER / companions.NAME, a["files"][companions.NAME]), s.N
    )
    data = PhotoBatch(grid)
    details = {}
    with gpu.device(details) as device:
        st, rows, n, took = learn(data, device)
    sha = c.install(WEIGHTS, lambda stream: stream.write(save(st)))
    test = fovea.PointNet()
    test.load_state_dict(load_file(c.check(WEIGHTS, sha)), strict=True)
    assert all(torch.equal(st[k], x) for k, x in test.state_dict().items())
    s.publish(
        "fit",
        t,
        bound,
        source=source,
        companion=companion,
        alphabet=alphabet,
        weights=sha,
        bytes=WEIGHTS.stat().st_size,
        trainable=n,
        updates=c.rows(LOG, rows),
        epochs=PASSES,
        steps=len(rows),
        images=len(rows) * BATCH,
        seed=s.SEED,
        learning_s=took,
        card=details,
        first=float(np.mean([r["loss"] for r in rows[:256]])),
        last=float(np.mean([r["loss"] for r in rows[-256:]])),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
