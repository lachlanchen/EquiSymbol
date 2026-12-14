"""Matched singleton latency. Preserve the archived comparison, even on disagreement."""

from __future__ import annotations

from base64 import b64encode
from contextlib import nullcontext
from time import perf_counter, perf_counter_ns
import os
import sys
import platform

import cv2
import numpy as np
import torch

from radial.stream_glance_reader import Reader
from radial.stream_interval_votes import fields, evidence
from radial.stream_edges import Edges
from research import grade_stream_votes as grade
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

run = grade.run
ARMS = run.ARMS
CODE = [
    "research/time_stream_votes.py",
    str(run.data.PUBLIC / "timing.md"),
    grade.HERE,
    "radial/stream_edges.py",
]
TOTAL = 64


def roster(grades):
    kept = []

    def include(row):
        kept.append((row["section"], row["index"]))

    for r in [x for x in grades if x["section"] == "baidu" and x["strict"]][:16]:
        include(r)
    chinese = {x["identity"]: x for x in grades if x["section"] == "zh"}
    for x in [r for r in grades if r["section"] == "en" and r["identity"] in chinese][:16]:
        z = chinese[x["identity"]]
        assert z["paragraph"] == x["paragraph"]
        include(x)
        include(z)
    for lang in ("en", "zh"):
        for r in [x for x in grades if x["section"] == "extra" and x["language"] == lang][:8]:
            include(r)
    if len(set(kept)) != TOTAL or len(kept) != TOTAL:
        raise ValueError("Timing sample short or contains duplicates")
    return kept


def choose(freeze, score):
    if not score or sha(grade.RESULT) != score:
        raise ValueError("Require the completed primary comparison")
    doc = read(grade.RESULT)
    assert doc["freeze"] == freeze and all(sha(k) == v for k, v in doc["code"].items())
    report, rows = run.recorded(freeze)
    order = roster(list(load_rows(grade.DETAIL, doc["private"])))
    result = {}
    for (source, q, p), reply in zip(run.requests(), rows, strict=True):
        assert all(reply[k] == v for k, v in source.items())
        key = source["section"], source["index"]
        if source["view"] == "intact" and key in order:
            assert key not in result
            result[key] = (q, p, reply)
    return report["bindings"], [result[key] for key in order]


def sequence(round_id):
    n = (round_id - 1) % len(ARMS)
    return ARMS[n:] + ARMS[:n]


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter_ns()


def detailed(net, arm, batch, device):
    elapsed = {}
    stamp = clock(device)

    def lap(label):
        nonlocal stamp
        now = clock(device)
        elapsed[label] = now - stamp
        stamp = now

    obs = net.observe(batch)
    p, b = obs.page, obs.bank
    lap("measure")
    if arm == "vote":
        h = net.layer.reader.states(p, b)
        lap("states")
        ends = net.layer.endpoints(h, p.sizes)
        lap("endpoint")
        logits = ends + 0.5 * evidence(*fields(net.layer.vote(h)))
        lap("interior")
    else:
        logits = net.layer(p, b)
        lap("score")
    (route,) = run.decisions(logits, p)
    out = run.ink_output(batch[0][1], route)
    lap("protect_and_copy")
    return out, elapsed


def one(net, arm, batch, device, parts):
    if parts:
        return detailed(net, arm, batch, device)
    start = clock(device)
    (out,) = net.predict(batch)
    return out, dict(total=clock(device) - start)


def verify(raw, expected, p):
    address, changed = Edges.receive(raw.edges)
    assert (
        not any(changed) and address.left == raw.left and address.subset(p).strip_labels() == raw.visual
    )
    item = dict(
        left=raw.left,
        right=raw.left + len(raw.visual),
        picture=raw.visual.fingerprint,
        edges=b64encode(raw.edges).decode(),
    )
    item["address"] = (item["left"], item["right"]) == (expected["left"], expected["right"])
    item["ink"] = item["picture"] == expected["picture"]
    item["equal"] = item["address"] and item["ink"] and item["edges"] == expected["edges"]
    return item


def summarize(observations):
    report = {}
    for arm in ARMS:
        these = [x for x in observations if x["arm"] == arm]
        groups = [[x for x in these if x["round"] == j] for j in range(8)]
        assert len(these) == 8 * TOTAL and all(
            [x["index"] for x in group] == list(range(TOTAL)) for group in groups
        )
        warm = [x for group in groups[1:-1] for x in group]
        timed = np.array([x["ns"]["total"] for x in warm]).reshape(6, TOTAL)
        laps = groups[-1]
        assert all(set(x["ns"]) == set(laps[0]["ns"]) for x in laps)
        rounds = timed.sum(1)
        center = float(np.median(rounds))
        assert center > 0
        report[arm] = dict(
            round_ns=rounds.tolist(),
            median_round_ns=center,
            ms_per_request=center / TOTAL / 1e6,
            median_ms=float(np.median(timed)) / 1e6,
            p95_ms=float(np.quantile(timed, 0.95)) / 1e6,
            measured=len(warm),
            parity_calls=len(these),
            same_address=sum(x["address"] for x in these),
            same_ink=sum(x["ink"] for x in these),
            same_all=sum(x["equal"] for x in these),
            unchanged_all_rounds=sum(
                all(x["equal"] for x in column) for column in zip(*groups, strict=True)
            ),
            component_mean_ms={
                key: sum(x["ns"][key] for x in laps) / TOTAL / 1e6 for key in laps[0]["ns"]
            },
        )
    for entry in report.values():
        entry["times_pages"] = report["pages"]["median_round_ns"] / entry["median_round_ns"]
    return report


def run_panel(rows, meta, device):
    nets = run.readers(meta, device)
    nets["off"] = Reader(nets["vote"].layer.reader)
    weights = {}
    for arm, net in nets.items():
        tensors = list(net.layer.parameters())
        if arm == "pages":
            tensors += list(net.eye.parameters())
        weights[arm] = dict(
            parameters=sum(x.numel() for x in tensors), parameter_bytes=sum(x.nbytes for x in tensors)
        )
    assert {k: v["parameters"] for k, v in weights.items()} == {
        k: {"pages": 40566178, "vote": 394211}.get(k, 381666) for k in ARMS
    }
    log = []
    for it in range(8):
        for arm in sequence(it):
            for i, (q, p, reply) in enumerate(rows):
                raw, ns = one(nets[arm], arm, [(q, p)], device, it == 7)
                check = verify(raw, reply["arms"][arm], p)
                log.append(
                    dict(
                        arm=arm,
                        round=it,
                        index=i,
                        source=reply["index"],
                        section=reply["section"],
                        ns=ns,
                        **check,
                    )
                )
        print("round", it, flush=True)
    return weights, log


@torch.inference_mode()
def main(hardware, freeze, score):
    if hardware not in ("cpu", "cuda") or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Pin one host CPU, optionally with GPU 0")
    start = perf_counter()
    target = run.data.PUBLIC / (hardware + ".json")
    ledger = run.data.HERE / (hardware + ".jsonl.gz")
    if target.exists() or ledger.exists():
        raise ValueError("Preserve timing")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if hardware == "cpu":
        cg = cpu()
    meta, rows = choose(freeze, score)
    run.base.previous.fit.data.lens.numerical()
    with run.train.job(0.64) if hardware == "cuda" else nullcontext() as owner:
        device = owner.device if owner else torch.device("cpu")
        assert owner is None or owner.gpus == (0,)
        energy = run.train.energy(owner.gpus) if owner else None
        weights, log = run_panel(rows, meta, device)
        done = run.train.energy(owner.gpus) if owner else None
        stats = summarize(log)
        binding = dict(freeze=freeze, score=score, code={k: sha(k) for k in CODE})
        cost = run.train.guard(start, 5400) if owner else receipt(cg, start)
        assert perf_counter() - start < 5400 and sha(grade.RESULT) == score and sha(run.FREEZE) == freeze
        assert list(load_rows(ledger, save_rows(ledger, log))) == log
        write(
            target,
            dict(
                timing=stats,
                weights=weights,
                hardware=hardware,
                cpu=next(iter(os.sched_getaffinity(0))),
                platform=platform.platform(),
                torch=str(torch.__version__),
                energy_mJ=[energy, done],
                cases=len(rows),
                calls=len(log),
                input_glyphs=sum(len(q) + len(p) for q, p, _ in rows),
                private=sha(ledger),
                bindings=binding,
                cost=cost,
            ),
        )
        print(sha(target), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
