"""Preserve the full competing span distribution on identical replay batches."""

from __future__ import annotations

import sys
from time import perf_counter
from copy import deepcopy
import numpy as np
import torch
from safetensors.torch import load_file

from radial.stream_deictic import Reader, Pointer, relation, SOFT
from radial.stream_spot import objective
from research import train_stream_insertion as base
from research import train_stream_deictic as prior
from research import reserve_stream_retention as panel
from research.stream_legend import sha, read, write
from research.stream_writing_draws import gpu, resources

INTACT = "ff27382843446c7955ba51cfb88c798ab59eb9ce67fd43bdc8ba3dfa741f0c25"
SEL = "5e192c957d836adfce8f3445c95dae2ac98bcac8b15a70a2287ebbd761a17a79"
REPORT = panel.PUB / "fit.json"
WEIGHTS = panel.ROOT / "retained-2.safetensors"
AVERAGE = panel.ROOT / "average.safetensors"
PROGRAM = "research/train_stream_retention.py"


def guidance(logits, reference, temperature=2.0):
    """Per-row T² KL, omitting masked alternatives exactly in both laws."""
    s = logits.flatten(1) / temperature
    q = reference.flatten(1).detach() / temperature
    q = q.log_softmax(-1)
    residual = (q - s.log_softmax(-1)).masked_fill(q.isneginf(), 0.0)
    return temperature**2 * (q.exp() * residual).sum(1)


def midpoint(first, second):
    a = first.state_dict()
    b = second.state_dict()
    assert a.keys() == b.keys()
    result = deepcopy(first)
    result.load_state_dict({k: 0.5 * a[k] + 0.5 * b[k] for k in a})
    return result


def bindings(pin):
    if not __debug__ or pin != SEL:
        raise ValueError("Reservation changed")
    panel.verified(SEL)
    existing = base.verify("intact", INTACT)
    return existing, dict(
        selection=SEL, parent=base.PARENT, continued=INTACT, source=sha(PROGRAM), earlier=base.program()
    )


def fitted(pin):
    if not __debug__ or not pin or sha(REPORT) != pin:
        raise ValueError("Need a verified terminal fit")
    r = read(REPORT)
    old, sources = bindings(SEL)
    assert sources == r["bindings"]
    assert r["parameters"] == old["parameters"] and r["seed"] == base.SEED
    assert sha(AVERAGE) == r["average"] and sha(WEIGHTS) == r["weights"]
    assert r["steps"] == old["steps"] and r["start"] == old["initial"]
    assert not r["resources"]["swap"]
    for j, (left, right) in enumerate(zip(old["epochs"], r["epochs"], strict=True), 1):
        for key in ["updates", "rows", "positions"]:
            assert left["training"][key] == right["training"][key]
        assert sha(panel.ROOT / f"retained-{j}.safetensors") == right["weight"]
    return r


def model(arm, pin, device):
    r = fitted(pin)
    if arm == "average":
        return Pointer.load(AVERAGE, r["average"], device=device)
    if arm == "retained":
        return Pointer.load(WEIGHTS, r["weights"], device=device)
    raise ValueError("Unknown reader")


def epoch(net, teacher, opt, bank, replay, e, planes, total, offset):
    start = perf_counter()
    net.train()
    history = []
    counts = [0, 0]
    for i, (ids, q, n, ans, other) in enumerate(base.steps(bank, replay, e)):
        old = i % 2
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            g["lr"] = 0.25 * prior.rate(offset + i + 1, total)
        x = planes[ids]
        if old:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ref = teacher(x, q, n)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(x, q, n)
        original = objective(y, ans)[0]
        keep = guidance(y, ref) if old else torch.zeros_like(original)
        pairs = 0 if other is None else SOFT * relation(y, ans[:, 0], other).sum()
        loss = (original.sum() + pairs + keep.sum()) / len(ids)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite loss")
        opt.step()
        counts[old] += len(ids)
        history.append(
            torch.stack(
                (
                    original.detach().double().sum(),
                    n.double().sum(),
                    norm.detach(),
                    loss.detach(),
                    keep.detach().double().sum(),
                )
            )
        )
        if (i + 1) % 1024 == 0:
            print(
                "epoch",
                e + 1,
                i + 1,
                round(float(loss.detach()), 6),
                round(perf_counter() - start, 2),
                flush=True,
            )
    totals = torch.stack(history).reshape(-1, 2, 5)
    assert torch.isfinite(totals).all() and counts[0] == base.data.N
    return dict(
        rows=counts,
        updates=len(history),
        nats=[float(totals[:, j, 0].sum()) / counts[j] for j in range(2)],
        positions=[int(totals[:, j, 1].sum()) for j in range(2)],
        gradient=float(totals[:, :, 2].max()),
        guidance=float(totals[:, 1, 4].sum()) / counts[1],
        seconds=perf_counter() - start,
    )


def main(pin):
    t = perf_counter()
    if any(f.exists() for f in (WEIGHTS, REPORT, AVERAGE, panel.ROOT / "retained-1.safetensors")):
        raise FileExistsError("Keep existing outputs")
    with gpu() as (ctx, cg):
        old, locked = bindings(pin)
        doc = base.audit.verify(old["data"], old["audit"])
        b = prior.verify(base.PARENT)
        prior.check(base.data.PRIOR)
        chosen = b["arms"]["paired"]
        assert chosen["weight"] == old["initial"]
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(base.SEED)
        net = Reader()
        net.load_state_dict(load_file(str(prior.snap("paired", chosen["selected"]))))
        net.to(ctx.device)
        teacher = deepcopy(net).eval().requires_grad_(False)
        bank = base.Insertions("intact", ctx.device)
        oldtrain = prior.Pages("fit", ctx.device)
        val = prior.Pages("dev", ctx.device)
        planes = torch.as_tensor(
            np.concatenate((np.load(base.data.DATA / "plane.npy"), np.load(base.data.PLANE))),
            device=ctx.device,
        )
        assert torch.isfinite(planes).all()
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.00025, betas=(0.9, 0.96), weight_decay=0.02, fused=True
        )
        params = sum(p.numel() for p in net.parameters())
        assert params == old["parameters"]
        steps = 2 * base.PASSES * doc["steps"]
        assert steps == old["steps"]
        ctrl = prior.run(net, "paired", val, planes, 0)
        print("initial", params, ctrl, flush=True)
        current = 0
        epochs = []
        for e in range(base.PASSES):
            stats = epoch(net, teacher, opt, bank, oldtrain, e, planes, steps, current)
            current += stats["updates"]
            assert current == 2 * doc["steps"] * (e + 1)
            out = panel.ROOT / f"retained-{e+1}.safetensors"
            state = prior.save(net, out)
            restored = Reader()
            restored.load_state_dict(load_file(str(out)))
            assert all(
                torch.equal(a.cpu(), b)
                for a, b in zip(net.parameters(), restored.parameters(), strict=True)
            )
            dev = prior.run(restored.to(ctx.device), "paired", val, planes, 0)
            row = dict(training=stats, validation=dev, weight=state, bytes=out.stat().st_size)
            print("snapshot", e + 1, row, flush=True)
            epochs.append(row)
        prior_state = load_file(str(prior.snap("paired", chosen["selected"])))
        assert all(torch.equal(v.cpu(), prior_state[k]) for k, v in teacher.state_dict().items())
        continued = Reader()
        continued.load_state_dict(load_file(str(base.path("intact", base.PASSES))))
        average = prior.save(midpoint(teacher.cpu(), continued), AVERAGE)
        assert locked == bindings(pin)[1] and perf_counter() - t < 7200
        write(
            REPORT,
            dict(
                bindings=locked,
                epochs=epochs,
                start=old["initial"],
                initial=ctrl,
                weights=state,
                average=average,
                steps=current,
                seed=base.SEED,
                parameters=params,
                resources=resources(ctx, cg, t),
            ),
        )
        fitted(sha(REPORT))
        print(sha(REPORT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
