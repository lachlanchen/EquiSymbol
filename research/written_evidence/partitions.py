"""The price of sharing one visual direction across written pieces.

Use the same layer-18 page as the alignment fit. Only the authenticated
training records are read. No answering model or held questions are needed.
"""

from __future__ import annotations

from collections import defaultdict, Counter
import sys
from pathlib import Path
import math

import numpy as np
import torch

from equisymbol.visual_dialogue import lookback, visual_quote
from research.follow_ink import project
from research.visual_dialogue import blocks
from .study import start, seal, c, f, PREFIX, R, M, E

# The page bank is identified by the projection embedded in the signed prefix.
# The fitted quote predictor has a different receipt.
PAGE_BANK = "be561a695f0986b86ba98fe55025c8e4994fb718b52d07a115e0a8bd99595b87"


def loss(t, p, h, w):
    # All cells in a positive target belong to its group mean.
    mask = t > 0
    if np.any(p[mask] <= 0):
        raise ArithmeticError("Incompatible support")
    row = np.nonzero(mask)[0]
    kl = np.bincount(
        row, weights=t[mask] * (np.log(t[mask]) - np.log(p[mask])), minlength=len(t)
    )
    residual = (t - p) @ h
    visual = (residual**2).mean(axis=-1)
    return np.array([w @ kl, w @ visual])


def grouped(labels, w, t):
    """Preserve repetition weights, including repeated pieces of one answer."""
    ix = {}
    loc = np.array([ix.setdefault(k, len(ix)) for k in labels])
    masses = np.bincount(loc, weights=w)
    means = np.zeros((len(ix), t.shape[1]), np.float64)
    np.add.at(means, loc, w[:, None] * t)
    return loc, masses, means / masses[:, None]


def refinement(labels, w, t, h):
    last = None
    costs = []
    gains = []
    check = []
    for label in labels:
        address, mass, centroid = grouped(label, w, t)
        avg = centroid[address]
        actual = loss(t, avg, h, w)
        costs.append(actual)
        if last is not None:
            parent, pmean = last
            i = np.zeros(len(mass), np.int64)
            i[address] = parent
            if not (i[address] == parent).all():
                raise ValueError("Nonnested grouping")
            gain = loss(centroid, pmean[i], h, mass)
            gains.append(gain)
            check.append(np.abs(costs[-2] - actual - gain).max())
        last = address, centroid
    if max(check) > 1e-8 or np.abs(costs[-1]).max() > 1e-8:
        raise ArithmeticError("Incorrect gap decomposition")
    return np.stack(costs), np.stack(gains), float(max(check))


def page(records, h):
    if len(records) != 4 or [v["mode"] for v in records] != ["photo", "typed"] * 2:
        raise ValueError("Wrong presentations")
    ws = []
    seq = []
    labels = []
    correction = 0
    grid = records[0]["student"]["planes"][0]
    for k, r in enumerate(records):
        ref = records[k // 2 * 2]
        if (
            r["key"] != records[0]["key"]
            or r["student"]["planes"][0] != grid
            or any(r[z] != ref[z] for z in ("id", "y", "locations"))
        ):
            raise ValueError("Cannot identify both modalities")
        if len(r["locations"]) != len(r["y"]) - 1 or not r["locations"]:
            raise ValueError("Wrong piece count")
        for j, cells in enumerate(r["locations"]):
            weights = np.zeros(len(h), np.float64)
            check = np.zeros(len(h), np.float32)
            for i, m in cells:
                if not 0 <= i < len(h) or not 0 < m <= 1:
                    raise ValueError("Wrong teacher law")
                weights[i] += m
                check[i] += m
            correction = max(correction, abs(weights.sum() - 1))
            weights /= weights.sum()
            correction = max(correction, np.abs(weights - check).max())
            if correction > 5e-6:
                raise ArithmeticError("Address mass changed")
            ws.append(0.25 / len(r["locations"]))
            seq.append(weights)
            labels.append((0, k // 2, (k // 2, r["y"][j]), (k // 2, j)))
    # Strip empty columns only after centering over all valid page cells.
    matrix = np.array(seq)
    keep = matrix.sum(0) > 0
    levels = list(zip(*labels, strict=True))
    costs, gains, drift = refinement(levels, np.array(ws), matrix[:, keep], h[keep])
    repeats = Counter(levels[2])
    return dict(
        costs=costs.tolist(),
        gains=gains.tolist(),
        max_drift=drift,
        correction=float(correction),
        content=len(ws),
        repeated=sum(v // 2 for v in repeats.values() if v > 2),
        unique=len(repeats),
        repeated_questions=len({q for (q, i), v in repeats.items() if v > 2}),
    )


def pages(prefix, bank):
    if len(prefix["files"]) != math.ceil(len(bank.steps) / blocks.STRIDE):
        raise ArithmeticError("Missing prefix blocks")
    train = project.material(bank.src, "training")
    seen = set()
    for first in range(0, len(bank.steps), blocks.STRIDE):
        seq = bank.steps[first : first + blocks.STRIDE]
        name = blocks.file(first)
        with blocks.reader(project.MEM / name, prefix["files"][name], first, seq) as fd:
            for i, parts in enumerate(seq, first):
                for k, group in enumerate(parts):
                    idx = fd.get_tensor(blocks.key(i, k, "row")).tolist()
                    x = fd.get_slice(blocks.key(i, k, "x"))
                    if idx != group or x.get_shape() != [
                        len(group),
                        project.shape([bank.rows[b] for b in group]),
                        2048,
                    ]:
                        raise ValueError("Wrong page batch")
                    for j, ix in enumerate(idx):
                        if ix % 4:
                            continue
                        num = ix // 4
                        record = bank.rows[ix]
                        source = record["student"]
                        n = source["planes"][0]["n"]
                        a, b = lookback.span(source["ids"], n)
                        if (
                            num in seen
                            or record["key"] != train[num]["key"]
                            or b >= len(source["ids"])
                        ):
                            raise ValueError("Wrong training paragraph")
                        seen.add(num)
                        p = x[j : j + 1, a:b, :]
                        if p.dtype != torch.bfloat16 or p.shape != (1, n, 2048):
                            raise ValueError("Wrong training page")
                        h = visual_quote.center(p, torch.ones(1, n, dtype=torch.bool))[
                            0
                        ]
                        if not torch.isfinite(h).all():
                            raise ArithmeticError("Nonfinite page")
                        row = page(bank.rows[ix : ix + 4], h.double().numpy())
                        yield dict(index=num, lang=train[num]["lang"], **row)
        print(first, len(seen), flush=True)
    if seen != set(range(3472)):
        raise ArithmeticError("Incomplete FIT partition")


def summarize(records):
    cost = np.mean([v["costs"] for v in records], axis=0)
    gains = np.mean([v["gains"] for v in records], axis=0)
    return dict(
        pages=len(records),
        **{
            k: sum(v[k] for v in records)
            for k in ("content", "unique", "repeated", "repeated_questions")
        },
        max_drift=max(v["max_drift"] for v in records),
        correction=max(v["correction"] for v in records),
        costs=cost.tolist(),
        gains=gains.tolist(),
        shares=np.divide(
            gains, cost[0], out=np.zeros_like(gains), where=cost[0] > 0
        ).tolist(),
        joint_share=(gains.sum(1) / cost[0].sum()).tolist(),
    )


def run(rule):
    c.check(E / "partitions.md", rule)
    tick = start("partitions")
    torch.set_num_threads(1)
    prefix = f.receipt("prefix", PREFIX)
    if prefix["projection"] != PAGE_BANK:
        raise ArithmeticError("Different frozen prefix")
    bank = project.Bank(PAGE_BANK)
    rows = sorted(pages(prefix, bank), key=lambda r: r["index"])
    if sum(v["content"] for v in rows) != 108204 - 13888:
        raise ValueError("Missing positions")
    groups = defaultdict(list)
    for item in rows:
        groups[item["lang"]].append(item)
    report = {k: summarize(g) for k, g in groups.items()}
    report["all"] = summarize(rows)
    seal(
        "partitions",
        tick,
        [
            E / "partitions.md",
            E / "proof.json",
            R / "partitions.py",
            R / "train.py",
            M / "lookback.py",
            Path("research/formal/WrittenEvidence.lean"),
            Path("research/visual_dialogue/blocks.py"),
            f.E / "prefix.json",
            f.E / "projection.json",
            f.R / "project.py",
        ],
        summary=report,
        levels=["page", "question", "piece", "position"],
        components=["location_nats", "average_feature_square"],
        prefix=PREFIX,
        rows=c.rows(E / "partitions.jsonl.gz", rows),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
