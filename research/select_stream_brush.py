"""Export just the selected prefix and set the refusal policy on the two development sets."""

from __future__ import annotations
import os
import sys
import resource
import time
import numpy as np
import torch
import cv2
from safetensors.torch import load_file, save_file

from radial.stream_brush import Brush, Reader, FORMAT, GROUP, WIDTHS, confidence
from research import train_stream_brush as fit
from research.stream_brush_data import PUBLIC, LOCAL, LETTERS, verified, read, write, sha
from research.stream_exam_kit import save_rows

ORDER = PUBLIC / "order.json"
ORDER_SHA = "38a21d88ebdd58beff2e030d86cb6eb3a83dde3fb85cd07f8076b31c66f86693"
RELEASE = PUBLIC / "selection.json"
ADDRESS = LOCAL / "export/reader.json"
LEDGER = LOCAL / "development-scores.jsonl.gz"
SOURCES = ("hand", "brush")
BATCH = 64


def restore(pins, order_sha=ORDER_SHA):
    if not __debug__ or sha(ORDER) != order_sha or order_sha != ORDER_SHA:
        raise ValueError("Unknown order")
    h = read(ORDER)
    assert h["pins"] == fit.lock(fit.DIGEST)
    models = {}
    for k in fit.METHODS:
        w, log = fit.path(k)
        if sha(log) != pins[k]:
            raise ValueError("Changed terminal fit")
        q = read(log)
        assert q["method"] == k and q["pins"] == h["pins"]
        assert (q["steps"], q["batch"], q["seed"]) == (fit.STEPS, fit.TOTAL, fit.SEED)
        assert (q["initial"], q["order"], q["exposures"]) == (h["initial"], h["order"], h["exposure"])
        assert q["weights"] == sha(w)
        m = Brush(h["classes"])
        m.load_state_dict(load_file(str(w)), strict=True)
        m.eval().requires_grad_(False)
        models[k] = m
    return models


def group_tests(tiles, rng, n=1024):
    if len(tiles) < 2:
        raise ValueError("Need at least two glyphs")
    shuffled = rng.permutation(len(tiles))
    ids = np.arange(4 * n).reshape(n, 4) % len(tiles)
    y = fit.contrast(tiles[shuffled[ids]].float() / 255.0)
    return y[:, None]


def fold(logits, labels):
    choice, peak, style, mass = confidence(logits, labels)
    return dict(id=choice, confidence=peak, group=style == GROUP, detector=mass)


def metric(labels, w):
    m = w["id"] == labels
    return dict(
        n=len(labels),
        correct=int(m.sum()),
        accuracy=float(m.double().mean()),
        groups=int(w["group"].sum()),
    )


def take(summary):
    keys = list(summary)
    base = summary["direct128"]
    eligible = [
        k
        for k in ["nested32", "nested64", "nested128"]
        if all(
            1000 * (base[s]["correct"] - summary[k][s]["correct"]) <= 15 * base[s]["n"] for s in SOURCES
        )
    ]
    scores = {k: sum(summary[k][s]["accuracy"] for s in SOURCES) / len(SOURCES) for k in keys}
    return (eligible[0] if eligible else "direct128"), sorted(keys, key=lambda k: -scores[k]), scores


def precision(w, labels, t):
    accepted = (~w["group"]) & (w["confidence"] >= t)
    n = int(accepted.sum())
    correct = int(((w["id"] == labels) & accepted).sum())
    return dict(accepted=n, correct=correct, qualified=n * 5 >= len(labels) and correct * 10 >= 9 * n)


def calibrate(scores, labels):
    table = []
    first = None
    for i in range(101):
        threshold = i / 100
        row = {k: precision(scores[k], labels[k], threshold) for k in SOURCES}
        if first is None and all(r["qualified"] for r in row.values()):
            first = threshold
        table.append(dict(threshold=threshold, results=row))
    return first, table


def from_state(rule):
    return rule.rstrip("0123456789"), int(rule[-2:]) if not rule.endswith("128") else 128


def export(choice, models, classes, limit, pins):
    method, width = from_state(choice)
    reduced = models[method].compact(width)
    directory = ADDRESS.parent
    directory.mkdir(exist_ok=False)
    name = directory / "names.json"
    weights = directory / "encoder.safetensors"
    os.link(LETTERS, name)
    if width == 128:
        os.link(fit.path(method)[0], weights)
    else:
        save_file({k: p.contiguous() for k, p in reduced.state_dict().items()}, str(weights))
    assert classes == read(name)
    card = dict(
        format=FORMAT,
        width=width,
        classes=len(classes),
        threshold=limit,
        train=pins[method],
        choice=choice,
        parameters=sum(p.numel() for p in reduced.parameters()),
        names=reduced.names.numel(),
        files={p.name: sha(p) for p in (name, weights)},
    )
    write(ADDRESS, card)
    return Reader.load(ADDRESS, sha(ADDRESS)), card


def collapse(records):
    return {k: torch.cat([v[k] for v in records]) for k in records[0]}


@torch.inference_mode()
def run(direct, nested, order):
    start = time.perf_counter()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if any(p.exists() for p in (RELEASE, ADDRESS, LEDGER)):
        raise FileExistsError(RELEASE)
    pins = dict(direct=direct, nested=nested)
    models = restore(pins, order)
    alphabet, rows, (previous, extra) = verified(fit.READY, True)
    arrays = {}
    labels = {}
    for k in SOURCES:
        subset = [r for r in rows if r["origin"] == k]
        ids = np.array([r["i"] for r in subset]) - len(previous)
        assert min(ids) >= 0
        arrays[k] = torch.from_numpy(extra[ids])
        labels[k] = torch.tensor([r["label"] for r in subset])
        assert int(labels[k].min()) >= 0
    print("restored", round(time.perf_counter() - start, 2), flush=True)
    results = {}
    summary = {}
    for name, net in models.items():
        for k, pixels in arrays.items():
            buckets = {w: [] for w in WIDTHS}
            for x in pixels.split(BATCH):
                z, v = net.features(x[:, None].float() / 255.0)
                for width in WIDTHS:
                    buckets[width].append(fold(net.logits(z, width), v))
            for width in WIDTHS:
                key = name + str(width)
                obs = collapse(buckets[width])
                results.setdefault(key, {})[k] = obs
                summary.setdefault(key, {})[k] = metric(labels[k], obs)
            print(name, k, round(time.perf_counter() - start, 2), flush=True)
    choice, rank, means = take(summary)
    method, width = from_state(choice)
    net = models[method].compact(width)
    decoded = {}
    drift = 0.0
    primary = results[choice]
    for k, pixels in arrays.items():
        buckets = []
        for x in pixels.split(BATCH):
            h = x[:, None].float() / 255.0
            a, style = net(h)
            source = models[method]
            z, original = source.features(h)
            ref = source.logits(z, width)
            drift = max(drift, float((a - ref).abs().max()))
            assert torch.equal(style, original) and drift < 2e-4
            buckets.append(fold(a, style))
        decoded[k] = collapse(buckets)
        assert torch.equal(decoded[k]["id"], primary[k]["id"])
    t, curve = calibrate(decoded, labels)
    gate = {}
    rng = np.random.default_rng(73620)
    for k, pixels in arrays.items():
        x = group_tests(pixels, rng)
        m = collapse([fold(*net(y)) for y in x.split(BATCH)])
        accepted = (~m["group"]) & (m["confidence"] >= (t if t is not None else 2.0))
        gate[k] = dict(
            n=len(x),
            false=int(accepted.sum()),
            recognized_group=int(m["group"].sum()),
            false_without_refusal=int((~m["group"]).sum()),
        )
    limit = t if t is not None and all(d["false"] * 100 <= d["n"] for d in gate.values()) else None
    actor, card = export(choice, models, alphabet, limit, pins)
    if any(not torch.equal(p, actor.model.state_dict()[k]) for k, p in net.state_dict().items()):
        raise ValueError("Export drift")

    def ledgers():
        for k, g in results.items():
            for source, u in g.items():
                for j in range(len(u["id"])):
                    yield dict(method=k, source=source, j=j, **{a: b[j].item() for a, b in u.items()})

    ledger = save_rows(LEDGER, ledgers())
    record = dict(
        sources=pins,
        order=order,
        inputs=fit.READY,
        code=sha(__file__),
        release=sha(ADDRESS),
        export=card,
        counts=summary,
        ranking=rank,
        means=means,
        choice=choice,
        max_logit_change=drift,
        calibrated=t,
        curve=curve,
        multi=gate,
        threshold=limit,
        rows=ledger,
        pack_bytes=sum(p.stat().st_size for p in ADDRESS.parent.iterdir()),
        fixed_field_bytes=actor.grid.projected.numel() * 8,
        wall=time.perf_counter() - start,
        cpu=time.process_time(),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write(RELEASE, record)
    print("selection", sha(RELEASE), choice, sha(ADDRESS), limit, summary[choice], gate)


if __name__ == "__main__":
    run(*sys.argv[1:])
