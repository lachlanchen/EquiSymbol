"""Fit the scalar probability router on the released matching samples only."""

from __future__ import annotations
import time
import sys
import math

import numpy as np
import torch
from safetensors.torch import save_file

from radial.stream_match_router import Router, fields, statement, mix, INPUTS, CHANNELS
from radial.stream_visual_match import InkStem
from research import train_stream_visual_match as before
from research.prepare_stream_pair_training import STEPS, WIDTH, BS, read, write, sha, verified
from research.stream_writing_draws import gpu, resources

SEED = 841401
PLAN = "26eb3602fe9e6d53b1c315e57e6081e3b6960b4611763fa7c898ea7f82c8baa2"
TRAIN = "7110d497923cf8a9e986b3059383230860afcc38d906d33b21722f89f06e0265"
PREVIOUS = "280debea201baac36ce4f745825e584050282c68f810581c13f1efc5c208e15f"
PUB = before.PUB / "routing"
LOCAL = before.LOCAL / "routing"
FIT = PUB / "fit.json"
MODEL = LOCAL / "router.safetensors"
FILES = (*before.DECLARATIONS, "radial/stream_match_router.py", "research/train_stream_match_router.py")


def verify_material():
    if not __debug__ or sha(PUB / "plan.md") != PLAN:
        raise ValueError("Plan changed")
    material = verified(TRAIN)
    old = before.attest(PREVIOUS)
    assert old["material"] == TRAIN
    return (
        material,
        old,
        dict(previous=PREVIOUS, material=TRAIN, plan=PLAN, code={p: sha(p) for p in FILES}),
    )


def attest(pin):
    if not pin or not __debug__ or sha(FIT) != pin:
        raise ValueError("Invalid terminal parameters")
    r = read(FIT)
    _, old, bindings = verify_material()
    assert r["bindings"] == bindings and r["state"] == sha(MODEL)
    assert r["updates"] == STEPS and r["requests"] == BS * STEPS and r["seed"] == SEED
    return r, old


@torch.no_grad()
def prepare(views, draws, chunk=4096):
    """Materialize immutable per-question features in bounded slabs."""
    flat = draws.flatten(0, 1)
    x = views.new_empty((len(flat), INPUTS))
    probs = views.new_empty((len(flat), 2, WIDTH + 1))
    start = 0
    for batch in flat.split(chunk):
        q = views[batch[:, :1]]
        ids = batch[:, 1:-1]
        a, b = fields(q, views[ids.clamp_min(0)], (ids >= 0)[:, None, :])
        stop = start + len(batch)
        x[start:stop] = statement(q, a, b).squeeze(1)
        probs[start:stop] = torch.cat((a, b), 1)
        start = stop
    assert start == len(flat)
    return x.unflatten(0, draws.shape[:2]), probs.unflatten(0, draws.shape[:2])


def likelihood(p, y):
    return -p.gather(-1, y[:, None]).log().mean()


def learn(x, probabilities, draws):
    start = time.perf_counter()
    torch.manual_seed(SEED)
    model = Router().to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01, fused=True)
    avg = x.new_zeros(9)
    history = []
    for step in range(1, STEPS + 1):
        i = step - 1
        factor = (
            step / 256
            if step <= 256
            else 0.525 + 0.475 * math.cos(math.pi * (step - 256) / (STEPS - 256))
        )
        opt.param_groups[0]["lr"] = 0.003 * factor
        y = draws[i, :, -1]
        w = model(x[i])
        p, r = probabilities[i].unbind(1)
        result = mix(p, r, w)
        cost = likelihood(result, y)
        opt.zero_grad(set_to_none=True)
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
        opt.step()
        with torch.no_grad():
            avg += torch.stack(
                (
                    cost,
                    norm,
                    (result.argmax(-1) == y).float().mean(),
                    w.mean(),
                    w.square().mean(),
                    likelihood(p, y),
                    likelihood(r, y),
                    likelihood((p + r) / 2, y),
                    (p.argmax(-1) != r.argmax(-1)).float().mean(),
                )
            )
        if step % 512 == 0:
            vals = (avg / 512).tolist()
            if not all(map(math.isfinite, vals)):
                raise ArithmeticError("Invalid fit")
            history.append(
                dict(
                    step=step,
                    **dict(
                        zip(
                            (
                                "nats",
                                "norm",
                                "accuracy",
                                "brush",
                                "brush2",
                                "original_nats",
                                "brush_nats",
                                "equal_nats",
                                "disagree",
                            ),
                            vals,
                            strict=True,
                        )
                    ),
                )
            )
            print(step, *(round(x, 5) for x in vals), round(time.perf_counter() - start, 3), flush=True)
            avg.zero_()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    save_file(model.state_dict(), MODEL)
    recovered = Router.load(MODEL, sha(MODEL), x.device)
    with torch.no_grad():
        for i in [0, STEPS // 2, STEPS - 1]:
            torch.testing.assert_close(recovered(x[i]), model(x[i]), rtol=0, atol=0)
    return dict(
        updates=STEPS,
        requests=BS * STEPS,
        seed=SEED,
        history=history,
        parameters=before.count(model),
        bytes=MODEL.stat().st_size,
        state=sha(MODEL),
        seconds=time.perf_counter() - start,
    )


def main(rule):
    if rule != PLAN or FIT.exists() or MODEL.exists():
        raise ValueError("New fit requires the registered plan and empty output")
    LOCAL.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with gpu() as (run, root):
        doc, old, bindings = verify_material()
        device = run.device
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        a = before.first.encoder({}, "original", device)
        b = InkStem.load(before.STEM, old["stem"]["digest"], device)
        frames = np.memmap(before.BANK, dtype="u1", mode="c", shape=(doc["drawings"], 2, 48, 48))
        views = before.bank(a, b, torch.from_numpy(frames), device).clone()
        assert views.shape == (len(frames), CHANNELS) and torch.isfinite(views).all()
        queries = torch.from_numpy(np.load(before.DRAWS, allow_pickle=False)).to(
            device, dtype=torch.long
        )
        assert queries.shape == (STEPS, BS, WIDTH + 2)
        x, probs = prepare(views, queries)
        assert torch.isfinite(x).all() and torch.isfinite(probs).all()
        assert (probs.gather(-1, queries[:, :, -1, None, None].expand(-1, -1, 2, 1)) > 0).all()
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[..., 0]), atol=8e-7, rtol=0)
        print("cached", tuple(x.shape), round(time.perf_counter() - t, 3), flush=True)
        r = learn(x, probs, queries)
        assert bindings == verify_material()[2] and time.perf_counter() - t < 5400
        write(FIT, dict(**r, bindings=bindings, resources=resources(run, root, t)))
        attest(sha(FIT))
        print(sha(FIT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
