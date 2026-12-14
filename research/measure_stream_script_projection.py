"""Measure the normalized projection against every direction in the frozen field reader."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
from statistics import median
from hashlib import sha256
import sys
import numpy as np
import torch
import torch.nn.functional as F
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt
from research import emit_stream_script_ink as trial
from radial.stream_script_projection import Projection, decisions
from radial.stream_script_ink import images, trust

RULE = "3aa099056bc5b844ddd035b80da1a0211a55e9d2b8b6a056b62cc956c60ecc18"
PROOF = "f9a0565089163e063e242f0aab8b8713c031ae1687ea7a98cb7ea60e5a04d2da"
SCRIPT = "research/measure_stream_script_projection.py"
OUT = trial.HERE / "projection.json"
CHECK = "evidence/stream-v1/theory/stream-sphere.json"
INK = trial.ink
PIN = trial.HERE / "projection.md"


def clock(f):
    t = perf_counter()
    y = f()
    return y, perf_counter() - t


def bind(seal):
    assert sha(PIN) == RULE and sha(CHECK) == PROOF and sha(trial.OUT) == seal
    original = read(trial.OUT)
    release = original["bindings"]["isolated"]
    assert trial.bindings(release) == original["bindings"]
    return dict(
        script=sha(SCRIPT),
        law=RULE,
        proof=PROOF,
        release=release,
        frozen=seal,
        projection=sha("radial/stream_script_projection.py"),
        weights=sha(INK.fit.paths("field")[1]),
    )


def times(net, factor, dense, pixels):
    pictures = images(pixels)
    z, _ = net.observe(pictures)
    data = {}
    for batch in (1, 8, 128):
        row = z[:batch]
        candidates = {
            "expanded": lambda: 32 * F.linear(row, dense),
            "rebuilt": lambda: 32 * F.linear(row, net.directions()),
            "compact": lambda: factor.project(row),
            "guarded": lambda: factor.guarded(row),
            "optical": lambda: net.observe(images(pixels[:batch])),
        }
        for fn in candidates.values():
            fn()
        traces = {k: [] for k in candidates}
        for i in range(11):
            keys = list(candidates)
            for name in keys if i % 2 == 0 else keys[::-1]:
                _, dur = clock(candidates[name])
                traces[name].append(dur)
        data[str(batch)] = dict(samples=traces, median={k: median(v) for k, v in traces.items()})
    return data


def validate():
    return dict(
        positions=0,
        winners=0,
        mass_half=0,
        gates=0,
        binary16=0,
        used_binary16=0,
        max_p_error=0.0,
        max_runner_error=0.0,
    )


def compare(report, before, after, k, k2):
    t, u, v = before
    a, b, c = after
    report["positions"] += len(t)
    report["winners"] += int((a != t).sum())
    report["mass_half"] += int(((b >= 0.5) != (u >= 0.5)).sum())
    report["gates"] += int((k != k2).sum())
    mismatch = (u.half() != b.half()) | (v.half() != c.half())
    report["binary16"] += int(mismatch.sum())
    report["used_binary16"] += int((mismatch & k & k2).sum())
    report["max_p_error"] = max(report["max_p_error"], float((u - b).abs().max()))
    report["max_runner_error"] = max(report["max_runner_error"], float((v - c).abs().max()))


def evaluate(net, factor, dense, data, archived):
    raw, guard = validate(), validate()
    limits = Counter()
    result = Counter()
    match = {k: Counter() for k in ("cpu", "factored", "guarded")}
    small = float("inf")
    for lo in range(0, len(data), 128):
        pixels = data[lo : lo + 128]
        if lo % 16384 == 0:
            print("checked", lo, flush=True)
        (z, s), cost = clock(lambda: net.observe(images(pixels)))
        result["trunk_seconds"] += cost
        style = s.softmax(-1)
        scores, dt = clock(lambda: 32 * F.linear(z, dense))
        result["expanded_seconds"] += dt
        compact, dt = clock(lambda: factor.project(z))
        result["factored_seconds"] += dt
        gap = scores.topk(2, dim=1).values
        small = min(small, float((gap[:, 0] - gap[:, 1]).min()))
        diff = compact.double() - scores.double()
        delta = diff.abs().amax(1)
        limits["max_logit_error"] = max(limits["max_logit_error"], float(delta.max()))
        bounds = 2 * delta.double()
        margins = gap[:, 0].double() - gap[:, 1].double()
        stable = margins > bounds
        result["strict_from_coordinate"] += int(stable.sum())
        prior = decisions(scores)
        r, u, v = prior
        relative = diff.double() - diff.gather(1, r[:, None]).double()
        relative.scatter_(1, r[:, None], -torch.inf)
        high = relative.amax(1)
        relative.scatter_(1, r[:, None], torch.inf)
        low = relative.amin(1)
        centered = margins > high
        result["strict_centered"] += int(centered.sum())
        shift = scores.double() - gap[:, :1].double()
        shift.scatter_(1, r[:, None], -torch.inf)
        log_tail = shift.exp_().sum(1).log()
        yes = log_tail + high <= -1e-10
        no = log_tail + low > 1e-10
        result["stable_top_and_threshold"] += int((centered & (yes | no)).sum())
        result["finite_no_margin"] += int((~centered).sum())
        for score in (scores, compact):
            residual = (score.softmax(-1).sum(-1) - 1.0).abs().max()
            limits["mass_error"] = max(limits["mass_error"], float(residual))
        other = decisions(compact)
        gate = trust(u, style)
        compare(raw, prior, other, gate, trust(other[1], style))
        guarded, branch = factor.guarded(z)
        result["block_replay"] += int(branch.sum())
        revised = decisions(guarded)
        compare(guard, prior, revised, gate, trust(revised[1], style))
        old = archived[lo : lo + len(z)]
        gpu = trust(old[:, 1], old[:, 2:])
        for k, (i, p, _) in (("cpu", prior), ("factored", other), ("guarded", revised)):
            dest = match[k]
            use = trust(p, style)
            dest["different_address"] += int((i != old[:, 0]).sum())
            dest["different_gate"] += int((use != gpu).sum())
            dest["different_effect"] += int(((use != gpu) | (use & gpu & (i != old[:, 0]))).sum())
            dest["max_confidence_error"] = max(
                dest["max_confidence_error"], float((old[:, 1] - p).abs().max())
            )
    assert raw["positions"] == guard["positions"] == len(archived) == 130024
    return dict(
        raw=raw,
        guarded=guard,
        limits=dict(limits),
        nearest_margin=small,
        transport=match,
        checks=dict(result),
    )


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    unit = cpu()
    if not __debug__ or OUT.exists():
        raise ValueError("Use the first measured release")
    fixed = bind(pin)
    first = read(INK.OUT)
    torch.set_float32_matmul_precision("highest")
    names, all_pixels = INK.old.inputs()
    assert sha256(all_pixels).hexdigest() == first["pixels_sha256"]
    archived = np.empty((len(names), 5), dtype="f4")
    for j, (key, row) in enumerate(zip(names, load_rows(INK.OUTPUT, first["ledger"]), strict=True)):
        assert all(key[k] == row[k] for k in key)
        archived[j] = row["readings"]["field"]
    del names
    net = INK.reader("field", "cpu")
    dense, expand = clock(net.directions)
    factor, prepare = clock(lambda: Projection(net))
    budget = factor.storage()
    reference = dense.numel() * dense.element_size()
    array = torch.from_numpy(all_pixels)
    wall = times(net, factor, dense, array[:128])
    data = evaluate(net, factor, dense, array, torch.from_numpy(archived))
    start = wall["1"]["median"]
    rules = dict(
        fast=start["compact"] < start["expanded"],
        storage=5 * sum(budget.values()) <= reference,
        votes=data["raw"]["winners"] == data["raw"]["gates"] == 0,
    )
    assert fixed == bind(pin)
    write(
        OUT,
        dict(
            bindings=fixed,
            dense_bytes=reference,
            factor_bytes=budget,
            seconds=dict(expand=expand, compact=prepare),
            timings=wall,
            data=data,
            checks=rules,
            optional=all(rules.values()),
            cost=receipt(unit, t),
        ),
    )
    print("terminal", sha(OUT), rules, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
