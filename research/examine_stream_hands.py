"""Seal all single-picture readings from the same three eyes, without a dataset-specific alphabet."""

from __future__ import annotations
from hashlib import sha256
from itertools import chain
import sys
from time import perf_counter
import numpy as np
import torch
from research import emit_stream_hands as test
from research.stream_exam_kit import save_rows
from research.stream_legend import write, sha
from research.emit_stream_excerpts import bound

sight = test.train.sight
source = sight.source
OUT = test.HERE / "isolated-freeze.json"
OUTPUT = test.train.LOCAL / "individual.jsonl.gz"
SCRIPT = "research/examine_stream_hands.py"
ARMS = ("field", *test.train.ARMS)


def samples(labels):
    return chain(source.hands(False, labels=labels), source.ancient("test", labels=labels))


def inputs():
    images = bytearray()
    identity = []
    for name, i, c, gray in samples(False):
        assert c is None
        a, b, v = source.signature(gray, i % 2048 == 0)
        identity.append(dict(source=name, ordinal=i, raw=a.hex(), camera=b.hex()))
        images.extend(v)
    assert len(identity) == 116323 + 13701
    return identity, np.frombuffer(images, "u1").reshape(len(identity), source.BYTES)


@torch.inference_mode()
def guess(eye, x):
    assert eye.alphabet == source.alphabet()
    result = []
    for i in range(0, len(x), 1024):
        image = x[i : i + 1024, None].to(eye.device, dtype=torch.float32)
        valid = torch.ones(image.shape[:2], device=eye.device, dtype=torch.bool)
        scores = eye.layer(image, eye.bank, valid).squeeze(1)
        assert scores.shape == (len(image), 34840) and torch.isfinite(scores).all()
        value, best = scores.max(1)
        norm = torch.logsumexp(scores, 1)
        scores.scatter_(1, best[:, None], -torch.inf)
        result.append(
            torch.stack((best.float(), (value - norm).exp(), value - scores.amax(1)), 1).cpu().numpy()
        )
    return np.concatenate(result, axis=0)


def rows(info, views):
    for i, r in enumerate(info):
        yield dict(
            **r, readings={k: [int(v[i, 0]), float(v[i, 1]), float(v[i, 2])] for k, v in views.items()}
        )


def main(freeze):
    start = perf_counter()
    if not __debug__ or OUT.exists() or OUTPUT.exists():
        raise ValueError("Unaltered isolated-picture panel required")
    torch.set_num_threads(1)
    test.run.lens.numerical()
    guard, _ = test.checked(freeze)
    fits = guard["bindings"]["models"]
    fixed = source.bindings()
    info, pairs = inputs()
    with test.run.lens.job(0.74) as worker:
        before = test.run.lens.energy(worker.gpus)
        field = sight.OpticalReader.load(source.SELECTION, device=worker.device)
        feat = torch.cat(
            [sight.observe(field.camera, pairs[k : k + 4096]) for k in range(0, len(info), 4096)]
        )
        assert feat.shape == (len(info), 384) and torch.isfinite(feat).all()
        durations = {}
        measurements = {}
        for k in ARMS:
            eye = field if k == "field" else test.reader(k, fits[k], device=worker.device)
            t = perf_counter()
            measurements[k] = guess(eye, feat)
            durations[k] = perf_counter() - t
        last = test.run.lens.energy(worker.gpus)
        assert sha(test.OUT) == freeze and source.bindings() == fixed
        digest = save_rows(OUTPUT, rows(info, measurements))
        result = dict(
            script=sha(SCRIPT),
            prior=freeze,
            inputs=fixed,
            models={"field": source.SELECTION, **fits},
            pixels_sha256=sha256(pairs.tobytes()).hexdigest(),
            n=len(info),
            ledger=digest,
            prediction_seconds=durations,
            energy_before=before,
            energy_after=last,
            cost=bound(start),
        )
    write(OUT, result)
    print("terminal", sha(OUT), result["n"], result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
