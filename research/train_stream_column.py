"""Freeze conditional name scores without changing either optical encoder."""

from __future__ import annotations
import argparse
import hashlib
from dataclasses import asdict
import json
import os
import resource
import time

import cv2
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

from radial.glyph_steady import SteadyCamera
from radial.stream_plate import PageReader, capture
from radial.stream_folio import Folio
from radial.stream_column import Column, FEATURES
from research.stream_roll import load
from research.stream_column_subjects import FILE as HEADINGS, selected, references
from research.emit_stream_plates import FIT as SENSOR, CONF, SEAL, DECISIONS, bindings as sensor_bindings
from research.stream_plate_sources import PUBLIC, PRIVATE, acquire, read, write, sha

SUBJECTS = "53e895a74b97542e4e95ad40b0b540da4f59f90792d16acf94ec07f9308860ee"
READER = "061495cc0214ee445c1bea5546db91a1f2c1e77a4375ac82827d161e8f018518"
OPTICAL = "5bd6172e87dc3e83bab74e28bae1396af61cec61715c7fbddc4a5b392af3c16e"
OUT = PUBLIC / "subject"
HIDDEN = PRIVATE / "subject"
WEIGHTS = OUT / "model.json"
FIT = OUT / "fit.json"
FREEZE = OUT / "freeze.json"
GUESSES = HIDDEN / "guesses.json"
ALPHABET = HIDDEN / "alphabets.json"
PENALTIES = (0.003, 0.03, 0.3)
ARM_NAMES = (
    "all",
    "last",
    "recent",
    "early",
    "sign",
    "ctc",
    "last_sign",
    "last_ctc",
    "mean",
    "reversed",
)
FILES = (
    "research/train_stream_column.py",
    "radial/stream_column.py",
    "research/stream_column_subjects.py",
    "tests/test_stream_column.py",
    PUBLIC / "column-fit.md",
    PUBLIC / "reading-plan.md",
    HEADINGS,
    SEAL,
    SENSOR,
)


def links():
    if (
        sha(HEADINGS) != SUBJECTS
        or sha(SEAL) != OPTICAL
        or sha(SENSOR) != READER
        or sha(DECISIONS) != read(SEAL)["ledger"]
    ):
        raise ValueError("Unexpected registration, panel, or detector")
    if read(SEAL)["bindings"] != sensor_bindings(READER):
        raise ValueError("Changed earlier model")
    return {str(f): sha(f) for f in FILES}


def start():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return PageReader.load(CONF / "reader.json", read(SENSOR)["card"]), Column(load(SteadyCamera))


def expense(t0, c0):
    return dict(
        elapsed=time.perf_counter() - t0,
        cpu=time.process_time() - c0,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        run=os.getenv("INVOCATION_ID"),
    )


def optical(part, sensor, reader):
    old = {r["id"]: r for r in read(DECISIONS) if r["part"] == "test"}
    for src in selected(part):
        raw = acquire(src)
        found = sensor.read(raw)
        page = capture(raw, found)
        stripped = Folio.read(page.framed()) if len(page) else page
        if not stripped.fingerprint == page.fingerprint or any(
            c.text or c.suggested for c in stripped.cells
        ):
            raise ValueError("Information reached unknown alphabet")
        if part == "test":
            previous = old[src["id"]]
            assert previous["png"] == src["png"] and previous["digest"] == page.fingerprint
        rec = dict(
            id=src["id"],
            png=src["png"],
            crops=len(page),
            digest=page.fingerprint,
            roles=[r.role for r in found],
        )
        result = reader.measure(stripped)
        if len(result):
            for p in (result.signs, result.lines):
                assert np.allclose(p.sum(1), 1.0, atol=1e-10, rtol=0)
            rec["sums"] = hashlib.sha256(result.signs.tobytes() + result.lines.tobytes()).hexdigest()
        yield rec, result


def targets(reader, refs):
    return [np.array([reader.indices[q] for q in codes if q in reader.indices], int) for codes in refs]


def objective(w, pages, penalty):
    """Group-softmax gradient. Variants are disjoint classifier outcomes."""
    if not pages:
        raise ValueError("No feasible training columns")
    loss = 0.0
    g = np.zeros_like(w)
    for x, k in pages:
        raw = x @ w
        mass = logsumexp(raw)
        group = logsumexp(raw[k])
        loss += mass - group
        p = np.exp(raw - mass)
        p[k] -= np.exp(raw[k] - group)
        g += p @ x
    return loss / len(pages) + 0.5 * penalty * (w @ w), g / len(pages) + penalty * w


def plans(data, ids):
    skip = dict(no_stream=0, no_subject=0)
    ok = []
    for (_, x), keys in zip(data, ids, strict=True):
        if x is None:
            skip["no_stream"] += 1
        if len(keys) == 0:
            skip["no_subject"] += 1
        if x is not None and len(keys):
            ok.append((x, keys))
    return ok, skip


def train():
    if FIT.exists() or WEIGHTS.exists() or FREEZE.exists():
        raise FileExistsError("Preserve the existing fit and release")
    t0, c0 = time.perf_counter(), time.process_time()
    guard = links()
    sensor, reader = start()
    print("optical alphabets", len(reader.names), flush=True)
    train_data = []
    dev_data = []
    used = {}
    data = {}
    proofs = {}
    guesses = {}
    for part, items in [("fit", train_data), ("dev", dev_data)]:
        refs = references(part, SUBJECTS)
        keys = targets(reader, refs)
        proofs[part] = []
        for r, out in optical(part, sensor, reader):
            if len(out):
                r["only_ctc"] = reader.top(out.lines[-1])[0].spelling
                r["last_feature"] = out.subset(slice(-1, None)).features() if part == "dev" else None
            items.append((r, out.features() if len(out) else None))
        data[part], skip = plans(items, keys)
        used[part] = {"included": len(data[part]), "total": len(items), "excluded": skip}
        print(part, used[part], time.perf_counter() - t0, flush=True)
        if part == "dev":
            dev_refs = refs
    candidates = []
    for penalty in PENALTIES:
        opt = minimize(
            objective,
            np.zeros(FEATURES),
            args=(data["fit"], penalty),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 120, "gtol": 1e-7, "ftol": 1e-11},
        )
        if opt.status not in (0, 1) or not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
            raise ValueError(opt.message)
        loss = float(objective(opt.x, data["dev"], 0)[0])
        decisions = []
        for (_, x), s in zip(dev_data, dev_refs, strict=True):
            pred = reader.rank(x, opt.x)[0].spelling if x is not None else None
            decisions.append(pred)
        score = sum(q in a for q, a in zip(decisions, dev_refs) if q)
        out = dict(
            penalty=penalty,
            updates=opt.nit,
            converged=bool(opt.success),
            norm=float(np.linalg.norm(opt.x)),
            gradient=float(np.linalg.norm(opt.jac)),
            cost=float(opt.fun),
            dev_loss=loss,
            hits=score,
            weights=opt.x.tolist(),
        )
        print("candidate", penalty, score, loss, opt.nit, opt.message, flush=True)
        guesses[str(penalty)] = decisions
        candidates.append(out)
    best = max(candidates, key=lambda c: (c["hits"], -c["dev_loss"], c["penalty"]))
    weights = np.array(best["weights"])
    dev_hits_last = sum(
        reader.rank(r["last_feature"], weights)[0].spelling in a
        for (r, x), a in zip(dev_data, dev_refs)
        if x is not None
    )
    dev_hits_ctc = sum(r["only_ctc"] in a for (r, x), a in zip(dev_data, dev_refs) if x is not None)
    for part, items in [("fit", train_data), ("dev", dev_data)]:
        for r, x in items:
            r.pop("last_feature", None)
            proofs[part].append(r)
    dest = HIDDEN / "optical-fit.json"
    write(dest, dict(rows=proofs, guesses=guesses))
    assert links() == guard
    write(WEIGHTS, dict(basis=reader.basis, weights=best["weights"]))
    result = dict(
        bindings=guard,
        model=sha(WEIGHTS),
        basis=reader.basis,
        union=len(reader.names),
        parameters=FEATURES,
        used=used,
        evidence=sha(dest),
        penalty=best["penalty"],
        selection=best["hits"],
        candidates=candidates,
        dev_last=dev_hits_last,
        dev_last_ctc=dev_hits_ctc,
        comparator="last" if dev_hits_last >= dev_hits_ctc else "last_ctc",
        **expense(t0, c0),
    )
    write(FIT, result)
    print("fit", sha(FIT), result["comparator"], dev_hits_last, dev_hits_ctc, flush=True)


def arms(reader, view):
    if not len(view):
        return {a: [] for a in ARM_NAMES}

    def read(seq):
        return reader.rank(seq.features()) if len(seq) else []

    a, b = view.signs, view.lines
    predictions = {
        "all": read(view),
        "last": read(view.subset(slice(-1, None))),
        "recent": read(view.subset(slice(-3, None))),
        "early": read(view.subset(slice(None, -3))),
        "sign": reader.top(a.mean(0)),
        "ctc": reader.top(b.mean(0)),
        "last_sign": reader.top(a[-1]),
        "last_ctc": reader.top(b[-1]),
        "mean": reader.top((a + b).mean(0) / 2),
        "reversed": read(view.subset(slice(None, None, -1))),
    }
    assert tuple(predictions) == ARM_NAMES
    return {k: [asdict(z) for z in v] for k, v in predictions.items()}


def validated_fit(pin):
    if not pin or sha(FIT) != pin:
        raise ValueError("Independent fit receipt required")
    fit = read(FIT)
    if (
        fit["bindings"] != links()
        or fit["model"] != sha(WEIGHTS)
        or fit["evidence"] != sha(HIDDEN / "optical-fit.json")
    ):
        raise ValueError("Fit provenance changed")
    return fit


def emit(pin):
    if FREEZE.exists() or GUESSES.exists() or ALPHABET.exists():
        raise FileExistsError("Preserve scored columns")
    t0, c0 = time.perf_counter(), time.process_time()
    fit = validated_fit(pin)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    sensor = PageReader.load(CONF / "reader.json", read(SENSOR)["card"])
    camera = load(SteadyCamera)
    reader = Column.load(camera, WEIGHTS, fit["model"])
    write(ALPHABET, dict(sign=camera.reader.sign.checked.detector.letters, ctc=camera.reader.alphabet))
    out = {}
    for part in ("dev", "test"):
        out[part] = []
        for meta, view in optical(part, sensor, reader):
            response = arms(reader, view)
            if len(view):
                again = reader.top((view.signs + view.lines).mean(0) / 2)
                assert response["mean"] == list(map(asdict, again))
            out[part].append(dict(meta, arms=response))
    write(GUESSES, out)
    assert json.loads(GUESSES.read_text()) == out and fit == validated_fit(pin)
    write(
        FREEZE,
        dict(
            fit=pin,
            answers=sha(GUESSES),
            alphabets=sha(ALPHABET),
            cases={p: len(rows) for p, rows in out.items()},
            arms=list(ARM_NAMES),
            **expense(t0, c0),
        ),
    )
    print("freeze", sha(FREEZE))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "emit"])
    ap.add_argument("pin", nargs="?")
    opt = ap.parse_args()
    if opt.stage == "fit":
        train()
    else:
        emit(opt.pin)
