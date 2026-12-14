"""Pixel, score, latency and transfer checks for the opt-in AVX2 kernel."""

from __future__ import annotations
from base64 import b64encode
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import os
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import cv2
from radial import stream_glance_cpu as native
from research import grade_stream_glance as grade
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

run = grade.run
RULE = "ad9ae8b233f0fa8ecf24601bb9a7d1622960337258a68415741aa3c6e50b383c"
ROOT = run.extra.PUBLIC / "cpu"
REPLAY = ROOT / "parity.json"
LOG = ROOT / "checks.jsonl.gz"
BOUND = (
    "research/verify_stream_glance.py",
    "radial/stream_glance_cpu.py",
    "radial/stream_glance_cpu.cpp",
    "radial/stream_thumbnail.cpp",
    "radial/stream_edges.py",
    "radial/quote_glance_cpu.py",
    "research/formal/StreamGlance.lean",
    "evidence/stream-v1/theory/glance.json",
    *grade.BOUND,
)


def bindings(score, tape):
    if (
        not __debug__
        or sha(grade.RESULT) != score
        or sha(run.FREEZE) != tape
        or read(grade.RESULT)["freeze"] != tape
        or sha(run.extra.PUBLIC / "native.md") != RULE
    ):
        raise ValueError("Primary outcomes required")
    assert sha(grade.LEDGER) == read(grade.RESULT)["evidence"]
    return dict(score=score, replies=tape, rule=RULE, files={p: sha(p) for p in BOUND})


def reference(f, length, expected):
    data = f.read(length * 96 * 4)
    if sha256(data).hexdigest() != expected or len(data) != length * 96 * 4:
        raise ValueError("Changed score matrix")
    return np.frombuffer(data, dtype="<f4").reshape(length, 96)


def difference(scores, target):
    verdict = np.isfinite(scores)
    legal = np.arange(scores.shape[0])[:, None] + np.arange(96) < scores.shape[0]
    if not (
        np.array_equal(verdict, legal)
        and np.isneginf(scores[~legal]).all()
        and np.array_equal(legal, np.isfinite(target))
    ):
        raise ValueError("Unexpected span support")
    # Both grids store binary32 values. Widen *before* differencing, then
    # enclose every subtraction by moving one binary64 step outwards.
    ref = target[legal].astype(np.float64)
    delta = scores[legal].astype(np.float64) - ref
    low = np.nextafter(delta.min(), -np.inf)
    high = np.nextafter(delta.max(), np.inf)
    spread = float(np.nextafter(high - low, np.inf))
    if len(ref) == 1:
        gap = None
    else:
        second, top = np.partition(ref, -2)[-2:]
        gap = max(0.0, float(np.nextafter(top - second, -np.inf)))
    certain = gap is None or gap > spread
    return dict(
        candidates=len(ref),
        score_error=float(np.abs(delta).max()),
        spread_upper=spread,
        gap_lower=gap,
        certified=certain,
    )


def transform(result, stored, source, raw):
    assert raw.fingerprint == stored["sha256"] and run.transfer.readback(source, stored) == raw
    check = result.pictures == source.take(range(result.start, result.stop)).strip_labels()
    assert check
    same = result.start == stored["left"] and result.stop == stored["right"]
    wire = b64encode(result.coordinate).decode()
    assert same == (wire == stored["edges"])
    if same:
        assert result.pictures == raw
    out = dict(
        arm="shift",
        left=result.start,
        right=result.stop,
        start=result.start,
        length=len(result.pictures),
        sha256=result.pictures.fingerprint,
        picture=result.pictures.fingerprint,
        anonymous=list(range(len(result.pictures))),
        stop="edge",
        rgba=sha256(run.serialize(result.pictures)).hexdigest(),
        edges=wire,
        probability=result.probability,
        runner_up=result.alternative or 0.0,
    )
    assert run.transfer.readback(source, out) == result.pictures
    return out, same


def replay(reader, data, folder, joint):
    archive = folder / "answers.zip"
    selected = iter(data)
    changed = set()
    by = {}
    table = []
    with open(folder / "shift.logits", "rb") as f, ZipFile(archive) as z:
        for sec in run.SECTIONS:
            batch = []
            by[sec] = batch
            for base, q, p in run.roster(sec, joint):
                row = deepcopy(next(selected))
                assert {k: row[k] for k in base} == base
                batch.append(row)
                if not run.scheduled(row):
                    assert sec == "transfer" and not row["arms"]
                    continue
                expected = reference(f, len(p), row["scores"]["shift"])
                old = row["arms"]["shift"]
                ref = grade.picture(z.read(old["rgba"]))
                t = perf_counter()
                obs = reader.observe(q, p)
                t1 = perf_counter()
                scores = reader.logits(obs)
                t2 = perf_counter()
                choice = native.decode(scores, p)
                t3 = perf_counter()
                enclosure = difference(scores, expected)
                alt, same = transform(choice, old, p, ref)
                diff = max(abs(old[k] - alt[k]) for k in ("probability", "runner_up"))
                if not same:
                    assert not enclosure["certified"]
                    changed.add(sec)
                row["arms"]["shift"] = alt
                table.append(
                    dict(
                        section=sec,
                        index=row["index"],
                        cells=len(q) + len(p),
                        distinct=len(obs.pictures),
                        **enclosure,
                        mass_error=diff,
                        address=same,
                        rgba=ref == choice.pictures,
                        selected=[choice.start, choice.stop],
                        picture=alt["sha256"],
                        coordinate=sha256(choice.coordinate).hexdigest(),
                        observe=t1 - t,
                        network=t2 - t1,
                        output=t3 - t2,
                    )
                )
            print(sec, len(table), len(changed), flush=True)
        assert next(selected, None) is None and f.read(1) == b""
    return by, changed, table


def regrade(by, changed, table, joint):
    index = {(v["section"], v["index"]): v for v in table}
    assert len(index) == len(table)
    old = {key: [] for key in run.SECTIONS}
    for r in load_rows(grade.LEDGER, read(grade.RESULT)["evidence"]):
        old[r["section"]].append(r)
    for sec, fn in zip(
        run.SECTIONS,
        (
            lambda rows: grade.original(rows, joint),
            grade.fresh,
            grade.additional,
            lambda rows: grade.inserted(rows, joint),
        ),
        strict=True,
    ):
        current = list(fn(by[sec])) if sec in changed else old[sec]
        for r, before in zip(current, old[sec], strict=True):
            assert r["index"] == before["index"] and r["doc"] == before["doc"]
            if sec == "transfer" and not r["supported"]:
                continue
            v = index[sec, r["index"]]
            x, y = r["arms"]["shift"], before["arms"]["shift"]
            assert v["picture"] == x["sha256"]
            if v["address"]:
                assert v["rgba"] and x["exact"] == y["exact"]
            v.update(old_exact=int(y["exact"]), cpu_exact=int(x["exact"]))


def reports(rows):
    return dict(
        n=len(rows),
        logits=sum(v["candidates"] for v in rows),
        max_logit_error=max(v["score_error"] for v in rows),
        max_probability_error=max(v["mass_error"] for v in rows),
        certified=sum(v["certified"] for v in rows),
        ties=sum(v["gap_lower"] == 0 for v in rows),
        widest_spread=max(v["spread_upper"] for v in rows),
        same_address=sum(v["address"] for v in rows),
        same_rgba=sum(v["rgba"] for v in rows),
        exact_changes=dict(Counter(f"{v['old_exact']}/{v['cpu_exact']}" for v in rows)),
        descriptive_seconds={k: sum(v[k] for v in rows) for k in ("observe", "network", "output")},
    )


def main(score, tape):
    t = perf_counter()
    root = cpu()
    if LOG.exists() or REPLAY.exists():
        raise FileExistsError(REPLAY)
    bound = bindings(score, tape)
    data, m = run.authenticated(tape)
    assert len(os.sched_getaffinity(0)) == 1
    assert cv2.getNumThreads() == 1
    _, joint = run.lexicon()
    net = native.Reader.load(m["bindings"]["terminals"]["fits"]["shift"])
    by, changed, rows = replay(net, data, run.NEW, joint)
    assert len(rows) == m["counts"]["shift"] and sha(run.FREEZE) == tape
    regrade(by, changed, rows, joint)
    reports_by = {sec: reports([v for v in rows if v["section"] == sec]) for sec in run.SECTIONS}
    details = reports(rows)
    exact = details["same_address"] == details["same_rgba"] == len(rows)
    cost = receipt(root, t)
    assert bound == bindings(score, tape) and cost["seconds"] <= 5400 and cost["swap_bytes"] == 0
    save_rows(LOG, rows)
    write(
        REPLAY,
        dict(
            bindings=bound,
            ledger=sha(LOG),
            sections=reports_by,
            all_inputs=details,
            same_all=exact,
            regraded=sorted(changed),
            cpu=next(iter(os.sched_getaffinity(0))),
            compiled=net.library.digest,
            compiled_bytes=net.library.bytes,
            layout_bytes=net.weights.nbytes,
            compiler=net.library.compile_seconds,
            cost=cost,
        ),
    )
    print(sha(REPLAY), details, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
