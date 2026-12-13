"""Decide suitability on calibration examples only, using the full address space."""

from __future__ import annotations
from hashlib import sha256
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from radial.stream_feature_carrier import Plane, FeatureCamera
from radial.stream_fast_field import compiled, FastField
from radial.stream_shared_brush import restore, SharedReader, SCALE
from research.select_stream_writing import data, selection, restore_net, apply, SEQUENCE
from research import select_stream_packed as prior
from research.train_stream_shared_brush import ROOT, PUB, STUDY, sealed, FIRST
from research.stream_writing_draws import stamp
from research.stream_brush_data import LETTERS
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

OPTION = PUB / "option.json"
RECORDS = ROOT / "calibration.jsonl.gz"
BOUNDS = ROOT / "margins.jsonl.gz"
PROGRAMS = (
    "research/select_stream_shared_brush.py",
    "research/select_stream_packed.py",
    "radial/stream_fast_field.py",
    "radial/stream_field_cpu.c",
    "radial/stream_feature_carrier.py",
)


def pins():
    return dict(programs={v: sha(v) for v in PROGRAMS}, prior=prior.checks())


def decision(doc, metrics, book):
    return prior.accept(metrics["faces"], dict(dense=metrics["dense"], refit=doc["refit"]), book)


def verify(pin):
    if not __debug__ or not pin or sha(OPTION) != pin:
        raise ValueError("unverified shared decision")
    info = read(OPTION)
    assert info["pins"] == pins()
    models, book = sealed(info["fit"])
    _, metrics, _ = prior.frozen(FIRST)
    assert info["outcome"] == decision(info["small"], metrics, book)
    assert sha(RECORDS) == info["records"] and sha(BOUNDS) == info["margins"]
    return models["refit"], info


def independent(net):
    # A NumPy implementation using explicit block indices. Sum in binary64.
    ids = net.names.numpy()
    atoms = net.atoms.double().numpy()
    n = len(ids)
    table = np.zeros((n, 128), dtype="f8")
    for j in range(16):
        for i in range(3):
            table[:, 8 * j : 8 * j + 8] += atoms[2 * i + j % 2, ids[:, i * 16 + j]]
    assert np.array_equal(table, net.rows(double=True).numpy())
    return F.normalize(torch.from_numpy(table), dim=1)


def same(a, b):
    assert a.dtype == b.dtype == torch.float64 and a.shape == b.shape
    assert a.numpy().tobytes() == b.numpy().tobytes()


def benchmark(grid, opt, z):
    result = {}
    for n in (1, 8, 96):
        assert len(z) >= n
        x = z[:n].contiguous()
        a, b = grid.scores(x)
        c, d = opt.scores(x)
        same(a, c)
        same(b, d)
        samples = {"torch": [], "cpu": []}
        backends = [("torch", grid), ("cpu", opt)]
        for rep in range(6):
            for key, obj in backends[:: (-1 if rep % 2 else 1)]:
                t = time.perf_counter()
                r, w = obj.scores(x)
                samples[key].append(time.perf_counter() - t)
                same(a, r)
                same(b, w)
                del r, w
        result[str(n)] = {k: dict(samples=v, median=float(np.median(v))) for k, v in samples.items()}
    return result


@torch.inference_mode()
def compare(net, fields, truth, digest, threshold, groups):
    table = independent(net)
    reader = SharedReader(net, read(LETTERS), threshold)
    old = reader.grid
    active = FastField(old)
    stats = benchmark(old, active, net.features(fields["hand"][:96, None].float() / 255.0)[0])
    reader.grid = active
    maximum = 0.0
    tested = verified = 0
    tic = time.perf_counter()
    for k, v in fields.items():
        ids = []
        for i, batch in enumerate(v.split(96)):
            z = net.features(batch[:, None].float() / 255.0)[0]
            baseline = SCALE * F.linear(F.normalize(z.double(), dim=1), table)
            scores, wire = active.scores(z)
            maximum = max(maximum, float(abs(scores - baseline).max()))
            assert torch.equal(scores.argmax(1), baseline.argmax(1))
            if i % 32 == 0:
                stock, raw = old.scores(z)
                same(stock, scores)
                same(raw, wire)
                verified += len(z)
            ids.append(scores.argmax(1))
            tested += len(z)
        assert torch.equal(torch.cat(ids), truth[k])
    assert tested == 22762 and maximum < 1e-9
    time_check = time.perf_counter() - tic
    cam = FeatureCamera(reader, digest)
    samples = [Image.fromarray(255 - r.numpy()) for v in fields.values() for r in v[:4]]
    samples.append(Image.fromarray(255 - groups[0, 0].mul(255).round().byte().numpy()))
    samples.append(Image.new("L", (48, 48), 255))
    checks = []
    for j, (img, p) in enumerate(zip(samples, cam.planes(samples), strict=True)):
        encoded = p.to_bytes()
        u = Plane.from_bytes(encoded)
        assert img.convert("RGBA").tobytes() == u.glyph.rgba
        assert np.array_equal(p.field, u.field)
        result = cam.expand(u)
        assert result.reading.glyph.rgba == u.glyph.rgba
        if j == len(samples) - 1:
            assert not result.reading.guesses
        else:
            char = reader.letters[
                (cam.layer.indices[result.reading.guesses[0]] + 1) % len(reader.letters)
            ]
            forced = cam.intervene(u.field, char)
            changed = cam.inspect(forced)
            assert changed.reading.text == char and changed.raster == result.raster
            assert np.array_equal(cam.intervene(forced), u.field)
        checks.append(dict(plane=sha256(encoded).hexdigest(), rgba=sha256(u.glyph.rgba).hexdigest()))
    return dict(
        queries=tested,
        scores=tested * len(table),
        max_abs=maximum,
        both_kernels=verified,
        time_check=time_check,
        planes=checks,
        benchmark=stats,
        norm_cache_bytes=old.inverse.nbytes,
    )


def run(pin):
    start = time.perf_counter()
    c = cpu()
    assert not any(x.exists() for x in (OPTION, RECORDS, BOUNDS))
    conf = pins()
    models, book = sealed(pin)
    initial, metrics, _ = prior.frozen(FIRST)
    _, doc = selection(read(STUDY / "packing.json")["pins"]["development"])
    labels = prior.goal(
        next(r for r in load_rows(SEQUENCE, doc["predictions"]) if r["model"] == "faces")
    )
    fields, gold, groups, calibration = data()
    assert doc["source"] == calibration
    records = []
    measurements = {}
    stats = {}
    for method in ["direct", "refit"]:
        net = restore(models[method], 24956).eval().requires_grad_(False)
        assert stamp(net.names.numpy()) == book["address_hash"]
        r, detail = apply(net, fields, gold, groups)
        print(method, [v["full_hits"] for v in r["records"].values()], r["threshold"], flush=True)
        measurements[method] = r
        records.append(dict(model=method, **detail))
        if method == "direct":
            safety, bounds = prior.safety(
                restore_net("faces", initial["faces"]), net, fields, gold, labels, prior.goal(detail)
            )
        stats[method] = compare(
            net, fields, prior.goal(detail), sha(models[method]), r["threshold"], groups
        )
        print(
            "field", method, stats[method]["max_abs"], round(time.perf_counter() - start, 2), flush=True
        )
    outcome = decision(measurements, metrics, book)
    assert conf == pins() and sealed(pin) == (models, book)
    write(
        OPTION,
        dict(
            outcome=outcome,
            fit=pin,
            pins=conf,
            small=measurements,
            safety=safety,
            comparison=stats,
            margins=save_rows(BOUNDS, bounds),
            records=save_rows(RECORDS, records),
            kernel=compiled()[1],
            cost=receipt(c, start),
        ),
    )
    verify(sha(OPTION))
    print("sealed", sha(OPTION), outcome, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
