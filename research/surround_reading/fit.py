"""Same 16 passes for each of six scene conditions, on three fixed seeds."""

from __future__ import annotations
import sys
from time import perf_counter
from hashlib import sha256
import numpy as np
import torch
from safetensors.torch import load_file, save

from research.glyph_reentry.train import fingerprint
from research.reading_field import study as gpu
from research.word_binding import observe, fit as old
from . import study as s
from .study import c, model as m


def batches(seed, n):
    rng = np.random.Generator(np.random.PCG64(seed))
    if n < 2:
        raise ValueError("Empty training set")
    passes = []
    for _ in range(old.PASSES):
        order = rng.permutation(n)
        seq = [order[j : j + old.BATCH] for j in range(0, n, old.BATCH)]
        if len(seq[-1]) == 1:
            seq[-2:] = [np.concatenate(seq[-2:])]
        passes.append(seq)
    return passes


def pair(data, obs, j):
    address = data["slot"][j]
    return (
        data["scene"].index_select(0, address).float(),
        data["question"].index_select(0, j).float(),
        data["count"][j],
        data["length"][j],
        obs.index_select(0, address).float(),
        data["index"][j],
        data["best"][j],
    )


def rng_mark(device):
    h = sha256(torch.get_rng_state().numpy().tobytes())
    if device.type == "cuda":
        h.update(torch.cuda.get_rng_state(device).cpu().numpy().tobytes())
    return h.hexdigest()


def train(seed, steps, data, obs, device):
    torch.manual_seed(seed)
    model = m.Reader()
    init = fingerprint(model.state_dict())
    model = model.train().to(device)
    groups = [
        dict(
            params=[p for p in model.parameters() if (p.dim() >= 2) == matrix],
            weight_decay=0.03 if matrix else 0.0,
        )
        for matrix in (True, False)
    ]
    opt = torch.optim.AdamW(
        groups, lr=0.0008, betas=(0.9, 0.98), fused=device.type == "cuda"
    )
    n = sum(map(len, steps))
    j = 0
    hist = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    for epoch, items in enumerate(steps):
        totals = torch.zeros(3, device=device)
        seen = 0
        for ids in items:
            j += 1
            for group in opt.param_groups:
                group["lr"] = old.rate(j, n)
            opt.zero_grad(set_to_none=True)
            loss, stats = model.loss(
                *pair(data, obs, torch.as_tensor(ids, device=device))
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            totals += len(ids) * torch.cat((stats, norm.detach().reshape(1)))
            opt.step()
            if j % 32 == 0 and not torch.isfinite(totals).all().item():
                raise FloatingPointError("Nonfinite update")
            seen += len(ids)
        assert seen == len(data["slot"])
        a, b, d = (totals / seen).tolist()
        if not np.isfinite([a, b, d]).all():
            raise FloatingPointError("Invalid pass")
        hist.append(
            dict(
                pass_id=epoch + 1,
                steps=j,
                questions=seen,
                seconds=perf_counter() - start,
                objective=a,
                proposal_accuracy=b,
                grad_norm=d,
            )
        )
    mark = rng_mark(device)
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    if any(not torch.isfinite(q).all().item() for q in state.values()):
        raise FloatingPointError("Invalid weights")
    return state, dict(
        initial=init,
        terminal=fingerprint(state),
        generator=mark,
        history=hist,
        parameters=sum(p.numel() for p in model.parameters()),
        steps=j,
    )


def restore(pin, device):
    info, b = s.read("fit", pin)
    models = {}
    for seed in s.SEEDS:
        family = {}
        for arm in m.ARMS:
            meta = info["fits"][str(seed)][arm]
            assert len(meta["history"]) == old.PASSES
            p = c.check(s.selector(seed, arm), meta["sha"])
            state = load_file(str(p), device="cpu")
            if fingerprint(state) != meta["terminal"]:
                raise ValueError("Weights changed")
            model = m.Reader()
            model.load_state_dict(state, strict=True)
            family[arm] = model.eval().requires_grad_(False).to(device)
        models[seed] = family
    return models, info, b


def learning(data, info, device):
    out = {str(i): {} for i in s.SEEDS}
    schedules = {s0: batches(s0, len(data["slot"])) for s0 in s.SEEDS}
    torch.set_float32_matmul_precision("high")
    for arm in m.ARMS:
        shape = tuple(info["field"]["feature_shape"])
        if arm != "marks":
            path = c.check(s.visual(arm), info["arrays"][arm]["sha"])
            values = np.load(path, allow_pickle=False)
            if values.shape != shape or values.dtype != np.float16:
                raise ValueError("Check support")
            obs = torch.as_tensor(values, device=device)
            del values
        else:
            obs = torch.zeros(shape, dtype=torch.float16, device=device)
        for seed in s.SEEDS:
            weights, r = train(seed, schedules[seed], data, obs, device)
            out[str(seed)][arm] = (weights, r)
            print(
                arm, seed, r["steps"], round(r["history"][-1]["seconds"], 3), flush=True
            )
        del obs
        torch.cuda.empty_cache()
    for seed in s.SEEDS:
        for k in ("initial", "generator", "parameters", "steps"):
            assert len(set(z[k] for _, z in out[str(seed)].values())) == 1
    return out, {str(i): old.digest(q) for i, q in schedules.items()}


def main(pin):
    t = s.start("fit", True)
    if any(s.selector(i, a).exists() for i in s.SEEDS for a in m.ARMS):
        raise FileExistsError("Check the previous installation")
    item, b = s.read("observe", pin)
    assert item["prior"] == s.OBSERVED
    cost = {}
    with gpu.device(cost) as device:
        device = torch.device(device)
        data, rec, p = observe.read(item["prior"], device)
        assert torch.all(data["count"] == 96).item() and len(data["slot"]) == 11129
        assert rec["roster"] == item["roster"]
        out, order = learning(data, item, device)
    b |= p | s.bind(s.R / "observe.py", s.R / "fit.py")
    c.verify(b)
    results = {}
    for seed in s.SEEDS:
        group = out[str(seed)]
        results[str(seed)] = {}
        for arm, (state, meta) in group.items():
            target = s.selector(seed, arm)
            payload = save(state)
            sha = c.install(target, lambda f, z=payload: f.write(z))
            if target.parent == s.D:
                target.chmod(0o644)
            check = load_file(str(target), device="cpu")
            m.Reader().load_state_dict(check, strict=True)
            assert fingerprint(check) == meta["terminal"]
            results[str(seed)][arm] = dict(meta, sha=sha, bytes=len(payload))
    s.publish(
        "fit",
        t,
        b,
        observed=pin,
        fits=results,
        orders=order,
        roster=item["roster"],
        passes=old.PASSES,
        exposure_per_fit=old.PASSES * len(data["slot"]),
        gpu=cost,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
