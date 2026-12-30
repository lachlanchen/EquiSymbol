"""Audit the local certificate with an independent recognizer on the full alphabet."""

import sys
from collections import Counter
from dataclasses import asdict
from itertools import groupby
from time import perf_counter

import numpy as np
import torch

from equisymbol import line_stability as test
from research.paired_type import study as old, learning as train
from research.writing_hands import study as hx, restore
from . import study as s
from .study import c

LOG = "certificates.jsonl.gz"


def decode(path):
    return [int(x) for x, _ in groupby(path) if x]


def verify(table, base, trial):
    assert np.array_equal(table.argmax(1), base)
    chosen = table[np.arange(len(table)), base]
    before = decode(base)
    variant = trial.apply(base)
    after = decode(variant)
    assert before != after
    worst = np.max(chosen.astype("f8") - table[np.arange(len(table)), variant])
    assert 0 <= trial.frame_gap <= trial.radius == worst
    # The strictly smaller neighborhood of a zero-cost witness is empty.
    if not worst:
        return 0
    permitted = (chosen[:, None].astype("f8") - table) < worst
    # A state stores the last address and the number emitted so far.
    states = {(0, 0)}
    peak = 1
    for row in permitted:
        sources = states
        states = set()
        addresses = np.flatnonzero(row).tolist()
        assert addresses
        for last, k in sources:
            for x in addresses:
                emit = x and x != last
                if emit:
                    if k == len(before) or before[k] != x:
                        raise ValueError("A cheaper path changes the transcript")
                    states.add((x, k + 1))
                else:
                    states.add((x, k))
        peak = max(peak, len(states))
    assert all(k == len(before) for _, k in states)
    return peak


def ranking(v, hit):
    v = np.asarray(v)
    hit = np.asarray(hit)
    pos = v[hit]
    neg = np.sort(v[~hit])
    if not len(pos) or not len(neg):
        return None
    left, right = np.searchsorted(neg, pos), np.searchsorted(neg, pos, "right")
    return float(np.mean(left + right) / 2 / len(neg))


def stats(rows):
    hits = np.array([r["exact"] for r in rows], bool)
    out = {
        "count": len(rows),
        "correct": int(hits.sum()),
        "expanded": sum(t["frame_gap"] < t["radius"] for t in rows),
        "adjacent": sum(len(t["replacement"]) == 2 for t in rows),
    }
    assert len(rows) == 192
    for key in ("radius", "frame_gap"):
        score = np.array([r[key] for r in rows])
        kept = np.argsort(-score, kind="stable")[: len(hits) // 2]
        out[key] = dict(
            auc=ranking(score, hits),
            median=float(np.median(score)),
            half_misses=int((~hits[kept]).sum()),
        )
    return out


def assess(rows):
    result = {}
    for name in hx.ALL:
        result[name] = {}
        for kind, mixed in (("shuffled", True), ("passage", False)):
            result[name][kind] = {}
            for label, held in (("held_font", True), ("earlier_fonts", False)):
                group = [
                    d
                    for d in rows
                    if d["camera"] == name and d["mixed"] == mixed and d["held"] == held
                ]
                result[name][kind][label] = stats(group)
                if (name, kind, label) == ("hands", "passage", "held_font"):
                    main = group
    x = np.array([r["radius"] for r in main])
    y = np.array([r["frame_gap"] for r in main])
    h = np.array([r["exact"] for r in main], bool)
    diff = []
    for j in np.random.default_rng(s.SEED).integers(len(h), size=(10000, len(h))):
        a = ranking(x[j], h[j])
        if a is not None:
            diff.append(a - ranking(y[j], h[j]))
    item = result["hands"]["passage"]["held_font"]
    limits = np.percentile(diff, [2.5, 97.5]).tolist() if diff else None
    value = None if not diff else ranking(x, h) - ranking(y, h)
    qualified = bool(
        16 <= h.sum() <= 176
        and limits
        and limits[0] > 0
        and item["radius"]["half_misses"] < item["frame_gap"]["half_misses"]
    )
    return result, dict(
        eligible=qualified, difference=value, interval=limits, dropped=10000 - len(diff)
    )


def inspect_frames(arr, truth, name, scalars):
    # Obtain the five highest labels independently of the prefix verifier.
    tic = perf_counter()
    winner = arr.argmax(-1, keepdim=True)
    best = arr.gather(-1, winner)
    next4, which = arr.scatter(-1, winner, -torch.inf).topk(4, dim=-1)
    ids = torch.cat((winner, which), dim=-1).cpu().numpy()
    scores = torch.cat((best, next4), dim=-1).cpu().numpy()
    scalars["five"] += perf_counter() - tic
    full = arr.cpu().numpy()
    for row, p, q, f in zip(truth, ids, scores, full, strict=True):
        tic = perf_counter()
        variant = test.shortlist(p, q, f.shape[1])
        scalars["shortlist"] += perf_counter() - tic
        tic = perf_counter()
        guess = p[:, 0].tolist()
        peak = verify(f, guess, variant)
        scalars["verify"] += perf_counter() - tic
        yield dict(
            camera=name,
            index=row["index"],
            path=c.digest(p[:, 0].astype("<i4").tobytes()),
            same=guess == row["path"],
            exact=decode(guess) == row["label"],
            peak=peak,
            mixed=row["balanced"],
            held=row["unfamiliar"],
            **asdict(variant),
        )


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "result",
        s.R / "run.py",
        "research/formal/LineStability.lean",
        s.A / "kernel.json",
        "equisymbol/line_stability.py",
        "tests/test_line_stability.py",
        hx.R / "restore.py",
        c.check(hx.path("check"), pin),
        c.check(old.path("material"), hx.MATERIAL),
        "equisymbol/paired_type.py",
        "equisymbol/line_encoder.py",
        gpu=True,
    )
    assert c.read(s.A / "kernel.json")["count"] == 11
    control = hx.read("check", pin)
    assert control["verified"]
    summary = hx.read("result", control["result"])
    done = hx.read("seal", summary["seal"])
    optical = hx.read("read", done["read"])
    cards = hx.read("restore", optical["training"])
    expected = list(hx.rows(cards, restore.LOG))
    torch.set_float32_matmul_precision("highest")
    meter = s.energy.energy()
    x, y = train.arrays(old.read("material", hx.MATERIAL))
    x = x[2 * train.m.N :]
    assert len(x) == 768
    table = []
    clock = Counter()
    for name in hx.ALL:
        sensor = restore.load(name, cards["training"], "cuda")
        gold = [r for r in expected if r["arm"] == name]
        assert len(gold) == len(x)
        for j in range(0, len(x), 96):
            layer, h = sensor.network.read(x[j : j + 96])
            for k in range(0, len(h), 6):
                u = layer[k : k + 6]
                detail = sensor.network.refine.dense(h[k : k + 6])
                logits = torch.cat(
                    (u[..., : train.g.EXT], detail + u[..., train.g.EXT :]), dim=-1
                )
                assert torch.isfinite(logits).all() and logits.shape == (
                    6,
                    192,
                    train.g.SIZE,
                )
                torch.cuda.synchronize()
                table.extend(
                    inspect_frames(logits, gold[j + k : j + k + 6], name, clock)
                )
            print(name, j + 96, round(sum(clock.values()), 2), flush=True)
    assert len(table) == 4 * 768
    stats_all, decision = assess(table)
    retained = sum(r["same"] for r in table)
    if retained != len(table):
        decision["eligible"] = False
    s.finish(
        "result",
        t,
        b,
        board=meter,
        previous=pin,
        files={LOG: c.rows(s.W / LOG, table)},
        statistics=stats_all,
        primary=decision,
        draws=10000,
        seconds=clock,
        matching_paths=retained,
        comparisons=len(table),
        frames=192 * len(table),
        classes=train.g.SIZE,
        peak_states=max(r["peak"] for r in table),
    )


if __name__ == "__main__":
    main(sys.argv[1])
