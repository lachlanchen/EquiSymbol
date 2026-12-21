"""Replay independent projection fits on identical one-question activations."""

from __future__ import annotations
from collections import Counter
import sys

import numpy as np
import torch
from equisymbol.visual_dialogue import ink_context as ctx
from research.stream_runtime import job
from research.follow_ink import machine

from . import produce as run, close, fit, geometry as g
from .study import c, R, E, M, CACHE, SEED, receive, publish, admission

FILE = CACHE / "geometry-replies.jsonl.gz"
NAMES = tuple(f"{m}-{s}" for s in g.SEEDS for m in g.MODES)


def models(primary, equi, controls, device):
    loaded = {}
    for phase, info in (("primary", primary), ("equi", equi), ("controls", controls)):
        folder = fit.FOLDER if phase == "primary" else g.FOLDERS[phase]
        for key, v in info["files"].items():
            net = ctx.restore(folder / (key + ".safetensors"), v, device)
            slot = f"{key}-{SEED}" if phase == "primary" else key
            if slot in loaded:
                raise ValueError("Duplicate condition")
            loaded[slot] = net
    if set(loaded) != set(NAMES):
        raise ValueError("Missing seed or loss")
    return {k: loaded[k] for k in NAMES}


def inputs(fd, meta, n, device):
    if n == 0:
        if meta is not None:
            raise ValueError("Unexpected representation")
        return None, None
    if meta["offset"] != fd.tell():
        raise ValueError("Repeated or skipped feature")
    size = 4 * (1 + n) * 2048
    raw = fd.read(size)
    if len(raw) != size or c.digest(raw) != meta["digest"]:
        raise ValueError("Damaged feature")
    a = np.frombuffer(raw, dtype="<f4").reshape(1, 1 + n, 2048)
    if not np.isfinite(a).all():
        raise ValueError("Invalid activation")
    x = torch.tensor(a, device=device)
    return x[:, :1], x[:, 1:]


@torch.inference_mode()
def write(external, models, device, totals):
    state = receive("returns", external)
    for name, sig in state["files"].items():
        c.check(run.OUT / name, sig)
    with (run.OUT / run.FILES[2]).open("rb") as fd:
        for case in c.consume(run.OUT / run.FILES[0], state["files"][run.FILES[0]]):
            out = {}
            for mode in ("first", "second"):
                m = case["methods"][mode]
                n = len(m["boxes"])
                rows = []
                for i, t in enumerate(m["views"]["frame"]):
                    q, k = inputs(fd, t["cache"], n, device)
                    calls = {}
                    for j, head in models.items():
                        pos, logs = ctx.choose(head, q, k) if n else (None, [])
                        source = (
                            m["candidates"][pos]
                            if n
                            else {
                                x: t["arms"]["predict"][x]
                                for x in ("stop", "png", "eqg", "ink", "opaque")
                            }
                        )
                        pred = dict(pick=pos, logs=logs, **source)
                        close.decision(pred, n)
                        arm, seed = j.split("-")
                        if arm in fit.MODES and int(seed) == SEED:
                            recorded = t["arms"][arm]
                            if pos != recorded["pick"] or any(
                                pred[x] != recorded[x] for x in source
                            ):
                                raise ValueError(
                                    "Different decision on original projection"
                                )
                            totals["replicated"] += 1
                            if logs != recorded["logs"]:
                                maximum = max(
                                    abs(x - y)
                                    for x, y in zip(logs, recorded["logs"], strict=True)
                                )
                                totals["log_drift"] = max(totals["log_drift"], maximum)
                        calls[j] = pred
                        totals["replies"] += 1
                    rows.append(dict(question=i, ask=t["ask"], arms=calls))
                out[mode] = rows
            totals["pages"] += 1
            if totals["pages"] % 100 == 0:
                print("matched", dict(totals), flush=True)
            yield dict(
                i=case["i"],
                key=case["key"],
                source=case["source"],
                style=case["style"],
                views=out,
            )
        if fd.read(1):
            raise ValueError("Unexpected additional activation")


def main(p):
    clock = admission("replicas", 20)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if FILE.exists():
        raise FileExistsError(FILE)
    frozen = receive("freeze", p)
    press = receive("returns", frozen["returns"])
    primary = receive("fit", frozen["fit"])
    controls = receive("controls", press["controls"])
    equi = receive("equi", controls["previous"])
    if not (
        press["fit"] == frozen["fit"] == equi["fit"] == controls["fit"]
        and press["files"] == frozen["files"]
        and primary["initial"] == controls["initial"] == equi["initial"]
    ):
        raise ValueError("Wrong fits")
    totals = Counter()
    with job(0.78) as owner:
        assert len(owner.gpus) == 1
        before = machine.sample(owner.gpus[0])
        heads = models(primary, equi, controls, owner.device)
        t = machine.now()
        digest = c.rows(FILE, write(frozen["returns"], heads, owner.device, totals))
        wall = machine.now() - t
        after = machine.sample(owner.gpus[0])
        peak = torch.cuda.max_memory_allocated()
        if peak > 19 << 30:
            raise MemoryError("Allocation")
    if (
        totals["pages"] != 594
        or totals["replicated"] != 4752
        or totals["replies"] != 59400
    ):
        raise ValueError("Missing decisions")
    publish(
        "replicas",
        dict(
            freeze=p,
            controls=press["controls"],
            files=frozen["files"],
            rows=digest,
            totals=dict(totals),
            before=before,
            after=after,
            peak=peak,
            elapsed_s=wall,
        ),
        clock,
        E / "freeze.json",
        E / "geometry.md",
        E / "controls.json",
        E / "equi.json",
        R / "fit.py",
        R / "replicate.py",
        R / "geometry.py",
        R / "close.py",
        R / "produce.py",
        M / "ink_context.py",
        M / "visual_quote.py",
        "research/stream_runtime.py",
        "research/follow_ink/machine.py",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
