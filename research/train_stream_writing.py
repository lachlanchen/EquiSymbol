"""Matched continuations from one handwriting checkpoint. No evaluation files."""

from __future__ import annotations

import math
import gc
import os
import sys
import time
import cv2
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from radial.stream_brush import Brush, WIDTHS, SCALE
from research.stream_legend import sha, read, write
from research.stream_writing_draws import (
    Draws,
    SEED,
    END,
    STEPS,
    ARMS,
    gpu,
    resources,
    bind,
    SINGLE,
    GROUPS,
    stamp,
)
from research.stream_writing_teacher import verify_state, VECTOR, CORE
from research.stream_writing_faces import LOCAL, PUB
from research.check_stream_writing_draws import CHECK
from research.stream_runtime import atomic_state
from research.train_stream_brush import CORE as ORIGINAL
from research.select_stream_brush import ADDRESS

PARENT = "3e9d76aff465c4a960e052949e051d0add7f684a2fc406d070f62ceb293e2ace"
FIT = PUB / "fit.json"
CONFIG = (
    "research/train_stream_writing.py",
    "research/stream_brush_data.py",
    "research/check_stream_writing_draws.py",
    "research/stream_legend.py",
)


def parent():
    if sha(ADDRESS) != PARENT:
        raise ValueError("original camera")
    spec = read(ADDRESS)
    assert spec["classes"] == 24956 and spec["width"] == 128
    for f, pin in spec["files"].items():
        assert sha(ADDRESS.parent / f) == pin
    return ADDRESS.parent / "encoder.safetensors"


def load_dense(path):
    net = Brush(24956)
    net.load_state_dict(load_file(str(path)), strict=True)
    return net


def inputs(data, audit, order):
    base = bind(data, audit)
    if sha(CHECK) != order or read(CHECK)["inputs"] != base:
        raise ValueError("mismatched schedules")
    assert all(sha(k) == v for k, v in read(CHECK)["checks"].items())
    return dict(
        inputs=base,
        parent=PARENT,
        initial=sha(parent()),
        order=order,
        programs={k: sha(k) for k in (*CONFIG, *ORIGINAL, *CORE)},
    )


def lr(i, steps):
    assert 1 <= i <= steps and steps in (STEPS, END)
    warm, peak = (512, 0.00075) if steps == STEPS else (256, 0.00025)
    return peak * min(i / warm, 0.52 + 0.48 * math.cos(max(i - warm, 0) * math.pi / (steps - warm)))


def kl(student, target):
    return F.kl_div(
        student.float().log_softmax(-1), target.detach().float().softmax(-1), reduction="batchmean"
    )


def neighbours(v, mask):
    z = F.normalize(v.float(), dim=1)
    return ((z @ z.T) / 0.1).masked_fill(mask, -1e4)


def loss(net, x, y, k, q, vision=None, ref=None, mask=None, unpack=None):
    """Normalize every width separately. Only singles receive a reading loss."""
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        z, style = net.features(x)
        aux = F.cross_entropy(style, k)
        z = z[: len(y)]
        # One reconstruction for all three classifier losses when the table is shared.
        table = unpack(net) if unpack is not None else None
        costs = []
        for w in WIDTHS:
            if table is None:
                logits = net.logits(z, w)
            else:
                logits = SCALE * F.linear(
                    F.normalize(z[:, :w].float()), F.normalize(table[:, :w].float())
                )
            costs.append(F.cross_entropy(logits, y))
        mean = sum(costs) / len(costs)
        if ref is not None:
            if vision is not None:
                raise ValueError("two teachers")
            with torch.no_grad():
                target = ref.logits(ref.features(x)[0][: len(y)])
    total = mean + 0.25 * aux
    consistency = mean.new_zeros(())
    if vision is not None:
        scores = neighbours(z, mask)
        truth = neighbours(vision.index_select(0, q), mask)
        consistency = kl(scores, truth)
        total = total + 0.35 * consistency
    if ref is not None:
        consistency = kl(logits, target)
        total = total + 0.5 * consistency
    values = [mean, aux, consistency, total, (logits.argmax(-1) == y).float().mean(), *costs]
    return total, torch.stack(values).detach()


def files(arm):
    if arm not in (*ARMS, "dense", "refit", "direct"):
        raise ValueError("wrong arm")
    return LOCAL / (arm + ".safetensors"), PUB / (arm + ".json"), LOCAL / (arm + "-optimizer.pt")


def save(path, net):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    state = {k: p.detach().cpu().contiguous() for k, p in net.state_dict().items()}
    assert all(t.isfinite().all() for t in state.values())
    save_file(state, str(tmp))
    loaded = load_file(str(tmp))
    assert loaded.keys() == state.keys() and all(torch.equal(loaded[k], v) for k, v in state.items())
    os.replace(tmp, path)
    return sha(path)


def execute(
    run, cg, pins, method, net, source, steps, initial, resume=None, vision=None, ref=None, unpack=None
):
    weights, card, snapshot = files(method)
    if weights.exists() or card.exists():
        raise FileExistsError(method)
    if snapshot.exists() != (resume is not None) or (resume and sha(snapshot) != resume):
        raise ValueError("supply exact resume sha")
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    d = run.device
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("highest")
    net.to(d, memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr(1, steps), betas=(0.9, 0.96), weight_decay=0.025, fused=True
    )
    if ref is not None:
        assert not ref.training and not any(p.requires_grad for p in ref.parameters())
    diagonal = torch.eye(SINGLE, dtype=torch.bool, device=d)
    last = 0
    logs = []
    elapsed = 0
    if resume:
        old = torch.load(snapshot, map_location="cpu", weights_only=True)
        assert (old["pins"], old["initial"], old["method"], old["order"]) == (
            pins,
            initial,
            method,
            source.record,
        )
        net.load_state_dict(old["net"], strict=True)
        opt.load_state_dict(old["opt"])
        last = old["step"]
        logs = old["logs"]
        assert 0 < last < steps and last == logs[-1]["step"] and last % 4096 == 0
        elapsed = logs[-1]["seconds"]
        torch.cuda.set_rng_state(old["random"])
        torch.random.set_rng_state(old["cpu_random"])
        del old
    print("begin", method, steps, last, source.record["order"], flush=True)
    totals = torch.zeros(9, device=d)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for i in range(last + 1, steps + 1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = lr(i, steps)
        x, y, k, q = source.draw(i - 1)
        objective, acc = loss(net, x, y, k, q, vision, ref, diagonal, unpack)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
        opt.step()
        totals[:-1] += acc
        totals[-1] += norm
        if i % 512 == 0 or i in (8, 32, 128, 256):
            scores = (totals / (i - last)).tolist()
            if not all(map(math.isfinite, scores)):
                raise ValueError("divergent training")
            t = elapsed + time.perf_counter() - begin
            if t > 5400:
                raise TimeoutError(method)
            vals = dict(
                zip(
                    ("nll", "source", "transfer", "loss", "accuracy", "d32", "d64", "d128", "gradient"),
                    scores,
                    strict=True,
                )
            )
            logs.append(dict(step=i, lr=lr(i, steps), **vals, seconds=t))
            print(
                method,
                i,
                *(round(a, 5) for a in scores[:5]),
                round(t, 1),
                round(i * (SINGLE + GROUPS) / t),
                flush=True,
            )
            if i % 4096 == 0 and i < steps:
                atomic_state(
                    snapshot,
                    dict(
                        net=net.state_dict(),
                        opt=opt.state_dict(),
                        pins=pins,
                        method=method,
                        order=source.record,
                        initial=initial,
                        step=i,
                        logs=logs,
                        random=torch.cuda.get_rng_state(),
                        cpu_random=torch.random.get_rng_state(),
                    ),
                )
                print("resume", method, i, sha(snapshot), flush=True)
            totals.zero_()
            last = i
    assert last == steps and all(sha(k) == v for k, v in pins["programs"].items())
    record = save(weights, net)
    report = dict(
        method=method,
        order=source.record,
        initial=initial,
        seed=SEED,
        steps=steps,
        schedule_used=stamp(source.order[:steps].cpu().numpy()),
        singles=SINGLE * steps,
        groups=GROUPS * steps,
        parameters=sum(p.numel() for p in net.parameters()),
        pins=pins,
        weights=record,
        bytes=weights.stat().st_size,
        curve=logs,
        resume=resume,
        compute=resources(run, cg, start),
    )
    write(card, report)
    print("terminal", method, sha(card), record, flush=True)
    return sha(card)


def order_check(source, key):
    expected = read(CHECK)["draws"][key]
    assert all(expected[k] == v for k, v in source.record.items())


def fit(data, audit, order, teacher, *sealed):
    t = time.perf_counter()
    if FIT.exists():
        raise FileExistsError(FIT)
    cv2.setNumThreads(1)
    pins = inputs(data, audit, order) | dict(teacher=teacher)
    meta = verify_state(teacher, pins["inputs"])
    done = {}
    with gpu() as (run, cg):
        for j, method in enumerate(ARMS):
            key = "repeat" if method == "repeat" else "faces"
            path, card, snapshot = files(method)
            assert len(sealed) <= len(ARMS)
            if card.exists():
                if j >= len(sealed) or sha(card) != sealed[j]:
                    raise ValueError("terminal pin needed")
                rec = read(card)
                assert rec["steps"] == STEPS and rec["pins"] == pins and rec["method"] == method
                assert rec["weights"] == sha(path) and rec["initial"] == pins["initial"]
                done[method] = sealed[j]
                continue
            resume = sealed[j] if j < len(sealed) else None
            start = time.perf_counter()
            dset = Draws(data, method, run.device)
            order_check(dset, key)
            assert meta["tiles"] == dset.record["tiles"] and meta["labels"] == dset.record["labels"]
            vision = None
            if method == "vision":
                assert sha(VECTOR) == meta["sha256"]
                vision = load_file(str(VECTOR), device="cuda:0")["vectors"]
                assert vision.shape == (dset.n, meta["target_width"])
            student = load_dense(parent())
            done[method] = execute(
                run, cg, pins, method, student, dset, STEPS, pins["initial"], resume, vision
            )
            assert time.perf_counter() - start <= 5400
            del student, dset, vision
            gc.collect()
            torch.cuda.empty_cache()
        assert pins == inputs(data, audit, order) | dict(teacher=teacher)
        assert verify_state(teacher, pins["inputs"]) == meta
        assert all(sha(files(k)[1]) == v for k, v in done.items())
        write(
            FIT,
            dict(
                pins=pins,
                arms=done,
                parameters=read(ADDRESS)["parameters"],
                resources=resources(run, cg, t),
            ),
        )
        print("validated", sha(FIT), flush=True)


if __name__ == "__main__":
    fit(*sys.argv[1:])
