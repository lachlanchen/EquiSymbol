"""Learn title family from anonymised optical populations on the existing teaching material."""

import sys
import math
from time import perf_counter as now
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save, load

from equisymbol.visual_dialogue import visual_binding as v
from research.reading_field import study as gpu
from research.glyph_reentry.train import fingerprint
from research.visual_quotation import prepare
from . import study as s
from .study import old, c

EPOCHS = 24
BATCH = 256
TOTAL = prepare.N // BATCH * EPOCHS
SMOKE = 16
BASE = old.MODEL / "subject.safetensors"


def rate(step):
    if step <= 192:
        return 0.003 * step / 192
    return 0.003 * (
        0.02 + 0.49 * (1 + math.cos(math.pi * (step - 192) / (TOTAL - 192)))
    )


def schedule():
    rng = np.random.default_rng(s.SEED)
    return (
        np.stack([rng.permutation(prepare.N) for _ in range(EPOCHS)])
        .astype("<i8")
        .reshape(-1, BATCH)
    )


@torch.no_grad()
def extract(net, arrays, device, n):
    data = [torch.as_tensor(x[:n], device=device) for x in arrays]
    frames, cells, spans = data
    j = torch.arange(cells.size(1), device=device)
    first, last, length = spans.long().unbind(1)
    valid = j[None, :] < length[:, None]
    title = (j[None, :] >= first[:, None]) & (j[None, :] <= last[:, None])
    letters = cells[..., 2].long()
    width = title.sum(-1)
    is_han = ((letters == v.HAN) & title).any(-1)
    is_word = ((letters < v.HAN) | (~title)).all(-1) & (
        (letters < v.HAN - 2) & title
    ).any(-1)
    assert bool(((is_han & (width == 1)) ^ is_word).all())
    ids = (cells[..., 1] / v.eye.SIZE_Y).long() * v.eye.COLS + (
        cells[..., 0] / v.eye.SIZE_X
    ).long()
    features = []
    for i in range(0, n, 64):
        ix = slice(i, i + 64)
        f, d = net.see(frames[ix])
        pick = ids[ix].unsqueeze(-1)
        vec = f.gather(1, pick.expand(-1, -1, f.shape[-1]))
        delta = d[:, :, 1:].gather(1, pick.expand(-1, -1, 2))
        g = net.letter(vec).float()
        features.append(v.observe(g, delta, ids[ix], valid[ix]))
    z = torch.cat(features)
    assert z.isfinite().all() and z.shape == (n, prepare.MAX, 10)
    return z, valid, is_han.float()


def learn(arrays, weights, device, trial):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = (
        v.output.restore(BASE, weights, v.eye.Locator())
        .requires_grad_(False)
        .to(device)
    )
    torch.manual_seed(s.SEED)
    head = v.Population()
    init = fingerprint(head.state_dict())
    size = sum(u.numel() for u in head.parameters())
    head.to(device)
    n = 2048 if trial else prepare.N
    t = now()
    x, mask, y = extract(model, arrays, device, n)
    torch.cuda.synchronize()
    prefix = now() - t
    counts = int(y.sum())
    if not trial:
        assert 2 * counts == n
    print("observations", n, counts, round(prefix, 2), flush=True)
    order = schedule()
    steps = SMOKE if trial else TOTAL
    if trial:
        r = np.random.default_rng(s.SEED)
        arr = np.stack([r.permutation(n) for _ in range(2)]).reshape(steps, BATCH)
    else:
        arr = order
    target = torch.as_tensor(arr, device=device)
    rates = torch.tensor([rate(i + 1) for i in range(steps)], device=device)
    opt = torch.optim.AdamW(
        head.parameters(),
        lr=rates[0],
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=True,
        capturable=True,
    )
    progress = []
    t = now()
    totals = torch.zeros(3, device=device, dtype=torch.float64)
    start = 0
    for i in range(steps):
        ids = target[i]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rates[i]
        expected = y.index_select(0, ids)
        logits = head(x.index_select(0, ids), mask.index_select(0, ids))
        loss = F.binary_cross_entropy_with_logits(logits, expected)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 2)
        opt.step()
        correct = ((logits.detach() > 0) == (expected > 0)).float().mean()
        totals.add_(torch.stack((loss.detach(), grad.detach(), correct)).double())
        if (i + 1) % 192 == 0 or i == steps - 1:
            means = (totals / (i + 1 - start)).tolist()
            assert all(map(math.isfinite, means))
            progress.append(
                dict(
                    first=start + 1,
                    last=i + 1,
                    nats=means[0],
                    grad=means[1],
                    correct=means[2],
                )
            )
            print("fit", i + 1, round(means[0], 6), round(means[2], 6), flush=True)
            totals.zero_()
            start = i + 1
    torch.cuda.synchronize()
    elapsed = now() - t
    head.cpu().eval()
    state = head.state_dict()
    assert all(z.isfinite().all() for z in state.values())
    binary = save(state)
    compare = v.Population().eval()
    compare.load_state_dict(load(binary))
    with torch.no_grad():
        a, b = x[:16].cpu(), mask[:16].cpu()
        assert torch.equal(head(a, b), compare(a, b))
    return binary, dict(
        steps=steps,
        exposures=BATCH * steps,
        seed=s.SEED,
        examples=n,
        precision="fp32",
        batch=BATCH,
        parameters=size,
        initializer=init,
        order=c.digest(order.tobytes()),
        steps_order=c.digest(arr.tobytes()),
        populations=dict(signs=counts, words=n - counts),
        optical_s=prefix,
        update_s=elapsed,
        progress=progress,
    )


def main(phase, method, prep, base, trial=None):
    if (
        phase not in ("trial", "fit")
        or (phase == "fit") != bool(trial)
        or method != s.METHOD
    ):
        raise ValueError("Expected phase and method")
    t = s.begin(phase)
    teaching, a = old.read("prepare", prep)
    fit, z = old.read("fit", base)
    assert (
        fit["prepare"] == prep
        and not fit["discarded"]
        and teaching["examples"] == 49152
    )
    c.check(BASE, fit["weights"])
    bindings = (
        a
        | z
        | s.bind(
            s.R / "fit.py",
            BASE,
            old.R / "prepare.py",
            "research/reading_field/study.py",
            "research/glyph_reentry/train.py",
        )
    )
    if trial:
        smoke, held = s.read("trial", trial)
        assert (
            smoke["steps"] == SMOKE
            and smoke["discarded"]
            and smoke["bindings"] == bindings
        )
        bindings |= held
        if s.OUT.exists():
            raise FileExistsError(s.OUT)
    arrays = prepare.read_material(teaching)
    energy = {}
    with gpu.device(energy) as device:
        payload, info = learn(arrays, fit["weights"], device, not trial)
    if trial:
        for k in ("order", "seed", "initializer", "parameters", "batch"):
            assert info[k] == smoke[k]
        assert info["steps"] == TOTAL and info["exposures"] == 24 * 49152
        c.verify(bindings)
        c.install(s.OUT, lambda f: f.write(payload))
        s.OUT.chmod(0o644)
        c.check(s.OUT, c.digest(payload))
    s.end(
        phase,
        t,
        bindings,
        trial=trial,
        prepare=prep,
        base=base,
        weights=c.digest(payload),
        bytes=len(payload),
        gpu=energy,
        discarded=not trial,
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
