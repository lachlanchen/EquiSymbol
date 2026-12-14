"""Paired training of our own historical eye. The partner supplies geometry during learning only."""

from __future__ import annotations
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from research import stream_oracle_fit as work, train_stream_open_sign as base
from research.stream_legend import read, sha, write
from research.stream_runtime import atomic_state

BIND = ["research/train_stream_oracle.py", "research/observe_stream_oracle.py"]
S = base.PAIRS * 2


def distances(z, v, y):
    """Dissimilar identities constrain local geometry; co-labelled variants can collapse."""
    skip = y[:, None] == y[None, :]

    def gram(a):
        return F.normalize((a @ a.T).masked_fill(skip, 0), dim=-1)

    x = gram(z)
    with torch.no_grad():
        t = gram(F.normalize(v.float(), dim=1))
    return 0.5 * (x - t).square().sum(1).mean()


def coefficient(i):
    return 0.5 * (1 + math.cos(math.pi * i / base.N))


def supervised(module, x, y, k, v, i):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        z, stage = module.eye(x)
    sim, scores = base.margin_scores(z, module.table, y)
    ident = F.cross_entropy(scores, y)
    period = F.cross_entropy(stage, k)
    pair = distances(z[:S], v, y[:S])
    total = ident + 0.35 * period + coefficient(i) * pair
    top = (sim[:S].argmax(1) == y[:S]).float().mean()
    return total, torch.stack([ident.detach(), period.detach(), pair.detach(), top])


def arm(tag):
    if tag not in work.TAGS:
        raise ValueError("unknown arm")
    return base.SEED + int(tag[-1]) - 1, tag.startswith("guided")


def checked(tag, pin):
    f, w, t = work.files(tag)
    if not pin or sha(f) != pin:
        raise ValueError(f"missing signed fit for {tag}")
    r = read(f)
    seed, guided = arm(tag)
    control = read(work.files("native-1")[0])
    if tag == "native-1":
        base.reviewed("all", work.ORIGINAL)
    else:
        if r["tag"] != tag or r["bound"] != work.pins(BIND) or guided != bool(r["partner"]):
            raise ValueError("fit has changed")
    if (r["seed"], r["selection"], r["draws"], r["steps"], r["batch"], r["eye"], r["params"]) != (
        seed,
        base.INPUT,
        control["draws"],
        base.N,
        base.B,
        control["eye"],
        control["params"],
    ):
        raise ValueError("curriculum drift")
    if sha(w) != r["weights"] or sha(t) != r["head"] or r["history"][-1]["step"] != base.N:
        raise ValueError("missing final assets")
    return r


def matched(releases):
    if list(releases) != list(work.TAGS):
        raise ValueError("all four fits in order")
    fits = {t: checked(t, p) for t, p in releases.items()}
    if fits["native-1"]["initial"] == fits["native-2"]["initial"]:
        raise ValueError("repeated initialization")
    for a, b in (("native-1", "guided-1"), ("native-2", "guided-2")):
        if fits[a]["initial"] != fits[b]["initial"] or fits[b]["control"] != releases[a]:
            raise ValueError("did not start at the same point")
    if (
        fits["guided-1"]["partner"] != fits["guided-2"]["partner"]
        or sha(work.VISION) != fits["guided-1"]["partner"]
    ):
        raise ValueError("visual provider changed")
    return fits


def run(owner, tag, design, pin=None, control=None):
    start = time.perf_counter()
    seed, guided = arm(tag)
    if tag == "native-1" or design != work.DESIGN or guided != (pin is not None and control is not None):
        raise ValueError("use the signed recipe and original first arm")
    if not guided and (pin or control):
        raise ValueError("no partner in native fits")
    f, w, t = work.files(tag)
    if any(p.exists() for p in (f, w, t)):
        raise FileExistsError(tag)
    cg = work.setup()
    bound = work.pins(BIND)
    device = owner.device
    target = None
    ref = (
        checked(tag.replace("guided", "native"), control) if guided else read(work.files("native-1")[0])
    )
    if guided:
        from research.observe_stream_oracle import table

        target = table(pin, device)
    torch.manual_seed(seed)
    source = base.Source("full", device)
    module = base.Training(13331).to(device, memory_format=torch.channels_last)
    initial = base.state_hash(module)
    if source.order != ref["draws"] or (guided and initial != ref["initial"]):
        raise ValueError("curriculum or initialization changed")
    optimizer = torch.optim.AdamW(
        module.parameters(), lr=base.rate(1), betas=(0.9, 0.96), weight_decay=0.025, fused=True
    )
    contract = dict(
        tag=tag,
        seed=seed,
        bound=bound,
        batch=base.B,
        selection=base.INPUT,
        steps=base.N,
        initial=initial,
        draws=source.order,
        params=sum(p.numel() for p in module.parameters()),
        eye=sum(p.numel() for p in module.eye.parameters()),
        control=control,
        partner=pin,
    )
    assert (contract["params"], contract["eye"]) == (3093801, 1387433)
    recovery = work.LOCAL / (tag + ".pt")
    history = []
    step = 0
    elapsed = 0.0
    if recovery.exists():
        saved = torch.load(recovery, map_location="cpu", weights_only=True)
        if saved["contract"] != contract or not 0 < saved["step"] < base.N or saved["step"] % 4096:
            raise ValueError("wrong recovery")
        module.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
        history, step, elapsed = saved["history"], saved["step"], saved["elapsed"]
        del saved
    print("start", tag, "weights", initial, step, flush=True)
    ready = time.perf_counter()
    prev = step
    total = torch.zeros(5, device=device)
    for i in range(step + 1, base.N + 1):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = base.rate(i)
        x, y, k = source.at(i)
        if guided:
            ids = source.ticket[i - 1, :S].long()
            loss, metrics = supervised(module, x, y, k, target[ids], i)
        else:
            loss, metrics = module(x, y, k, False)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(module.parameters(), 4.0)
        optimizer.step()
        total[:4] += metrics
        total[4] += grad.detach()
        if i in (8, 32, 128) or i % 512 == 0:
            a, b, c, d, e = (total / (i - prev)).tolist()
            if not math.isfinite(a + b + c + d + e):
                raise ValueError("nonfinite observed training")
            secs = time.perf_counter() - ready + elapsed
            history.append(
                dict(
                    step=i,
                    rate=base.rate(i),
                    identity=a,
                    stage=b,
                    relation=c if guided else None,
                    paired_diagnostic=None if guided else c,
                    train_top1=d,
                    grad=e,
                    seconds=secs,
                )
            )
            print(i, round(a, 5), round(b, 5), round(c, 5), round(d, 5), round(secs, 1), flush=True)
            prev = i
            total.zero_()
            write(
                work.LOCAL / (tag + "-progress.json"), dict(contract=contract, step=i, last=history[-1])
            )
            if i % 4096 == 0 and i < base.N:
                atomic_state(
                    recovery,
                    dict(
                        contract=contract,
                        step=i,
                        elapsed=secs,
                        history=history,
                        model=module.state_dict(),
                        optimizer=optimizer.state_dict(),
                        rng=torch.cuda.get_rng_state(),
                    ),
                )
    stage = Path(str(w) + ".part")
    save_file({k: z.contiguous() for k, z in module.eye.state_dict().items()}, str(stage))
    table = module.table.detach().cpu().numpy()
    temp = Path(str(t) + ".part")
    with temp.open("wb") as fout:
        np.save(fout, table, allow_pickle=False)
    old = load_file(stage)
    assert set(old) == set(module.eye.state_dict()) and all(
        torch.equal(old[k], v.cpu()) for k, v in module.eye.state_dict().items()
    )
    assert np.array_equal(np.load(temp), table) and np.isfinite(table).all()
    os.replace(stage, w)
    os.replace(temp, t)
    work.publish(
        f,
        dict(
            **contract,
            weights=sha(w),
            head=sha(t),
            history=history,
            bytes=w.stat().st_size,
            head_bytes=t.stat().st_size,
            historical_exposures=S * base.N,
            printed_controls=2 * base.KNOWN * base.N,
            same_drawing_pairs=source.same,
            setup=ready - start,
            total_seconds=time.perf_counter() - start + elapsed,
            **work.measures(owner, cg),
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) not in (3, 5):
        raise SystemExit("arm, plan SHA, [observation SHA, matched native fit SHA]")
    with work.single() as run_owner:
        run(run_owner, *sys.argv[1:])
