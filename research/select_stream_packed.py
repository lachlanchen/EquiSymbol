"""One immutable deployment decision before any new transfer inference."""

from __future__ import annotations

import gc
import sys
import time
from hashlib import sha256

from PIL import Image
import numpy as np
import torch
from torch.nn import functional as F

from radial.stream_brush import SCALE
from radial.stream_brush_field import DeferredReader
from radial.stream_packed_brush import PackedReader, PackedBrush
from radial.stream_feature_carrier import Plane, FeatureCamera
from research.select_stream_writing import (
    SIZES,
    SEQUENCE,
    data,
    restore_net,
    qualifies,
    selection,
    apply,
)
from research.train_stream_packed_brush import seal, GROUP
from research.stream_packed_dictionary import Stability
from research.train_stream_writing import files
from research.stream_writing_faces import LOCAL, PUB
from research.stream_writing_draws import stamp
from research.stream_brush_data import LETTERS
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

PROOF = "4dfd90cce693ff1d556accb664c03d97dfde8014d0ad587427c0eee49351567b"
DECISION = PUB / "option.json"
OBS = LOCAL / "converted.jsonl.gz"
STABLE = LOCAL / "margin.jsonl.gz"
IMPLEMENTATION = (
    "research/select_stream_packed.py",
    "radial/stream_feature_carrier.py",
    "radial/stream_brush_carrier.py",
    "research/formal/StreamPackedBrush.lean",
)


def checks():
    proof = PUB.parents[1] / "theory/packed-brush.json"
    assert sha(proof) == PROOF
    assert read(proof)["modules"][IMPLEMENTATION[-1]]["source"] == sha(IMPLEMENTATION[-1])
    return {k: sha(k) for k in IMPLEMENTATION} | {"theory": PROOF}


def accept(base, arms, packed):
    gates = {n: qualifies(arms["refit"], v) for n, v in [("dense", arms["dense"]), ("selected", base)]}
    ok = all(v["eligible"] for v in gates.values()) and packed["table_ratio"] >= 10
    return dict(controls=gates, optional=ok, automatic=False)


def frozen(pin):
    assert __debug__ and sha(DECISION) == pin
    h = read(DECISION)
    targets, pack = seal(h["fit"])
    paths, doc = selection(pack["pins"]["development"])
    key = doc["outcome"]["selected"]
    assert (
        targets.pop("selected") == paths[key] and sha(OBS) == h["records"] and sha(STABLE) == h["margin"]
    )
    assert h["codes"] == checks() and tuple(h["small"]) == GROUP
    assert accept(doc["models"][key], h["small"], read(files("direct")[1])["dictionary"]) == h["outcome"]
    return paths | targets, doc["models"] | h["small"], (key, h["outcome"]["optional"])


def goal(archive):
    return {k: torch.tensor(v["top"], dtype=torch.long) for k, v in archive["fields"].items()}


@torch.inference_mode()
def safety(old, new, fields, labels, expected, converted):
    direct = Stability(old.names, new.rows(double=True))
    out = {}
    cases = []
    for corpus, source in fields.items():
        observations = []
        for b in source.split(96):
            x = b[:, None].float() / 255.0
            z = old.features(x)[0]
            assert torch.equal(z, new.features(x)[0])
            observations.append(direct.check(z))
        a, b, p, q, margin = [torch.cat(col) for col in zip(*observations, strict=True)]
        assert torch.equal(a, expected[corpus]) and torch.equal(b, converted[corpus])
        u, v = a == labels[corpus], b == labels[corpus]
        assert not (p & (a != b)).any()
        out[corpus] = dict(
            questions=len(a),
            uniform=int(q.sum()),
            certified=int(p.sum()),
            unchanged=int((a == b).sum()),
            both_wrong=int((~u & ~v).sum()),
            unchanged_wrong=int((~u & (a == b)).sum()),
            gain=int((~u & v).sum()),
            loss=int((u & ~v).sum()),
            guaranteed_wrong=int((p & ~u).sum()),
        )
        cases.append(dict(corpus=corpus, margin=margin.tolist(), uniform=q.tolist(), stable=p.tolist()))
    return out, cases


@torch.inference_mode()
def agree(net, fields, gold, group, threshold, composite):
    """Compare all characters before and after coding, with and without live expansion."""
    reader = PackedReader if isinstance(net, PackedBrush) else DeferredReader
    # Compute the reference before DeferredReader replaces its table by normalized doubles.
    table = F.normalize(
        net.rows(double=True) if isinstance(net, PackedBrush) else net.names.double(), dim=1
    )
    sensor = reader(net, read(LETTERS), threshold)
    err = 0.0
    checks = 0
    wall = time.perf_counter()
    n = 0
    for k, source in fields.items():
        idx = []
        for b in source.split(96):
            z = net.features(b[:, None].float() / 255.0)[0]
            a = SCALE * F.linear(F.normalize(z.double(), dim=1), table)
            b, wire = sensor.grid.scores(z)
            err = max(err, float((b - a).abs().max()))
            assert torch.equal(a.argmax(1), b.argmax(1))
            idx.append(b.argmax(1))
            n += len(z)
            checks += a.numel()
        assert torch.equal(torch.cat(idx), gold[k])
    assert err < 1e-9 and n == sum(SIZES.values())
    seconds = time.perf_counter() - wall
    # Recover the exact bitmap from an intervened field. Include a group and a blank.
    eye = FeatureCamera(sensor, group)
    images = [Image.fromarray(255 - r.numpy()) for v in fields.values() for r in v[:4]]
    images.append(Image.fromarray(255 - composite[0, 0].mul(255.0).round().byte().numpy()))
    images.append(Image.new("L", (48, 48), 255))
    out = []
    for j, (picture, p) in enumerate(zip(images, eye.planes(images), strict=True)):
        wire = p.to_bytes()
        u = Plane.from_bytes(wire)
        assert u.glyph.rgba == picture.convert("RGBA").tobytes() and np.array_equal(p.field, u.field)
        v = eye.expand(u)
        assert v.reading.glyph.rgba == u.glyph.rgba
        if j < len(images) - 1:
            assert v.reading.guesses
            alternate = sensor.letters[
                (eye.layer.indices[v.reading.guesses[0]] + 1) % len(sensor.letters)
            ]
            edit = eye.intervene(u.field, alternate)
            changed = eye.inspect(edit)
            assert changed.reading.text == alternate and changed.raster == v.raster
            assert np.array_equal(eye.intervene(edit), u.field)
        else:
            assert not v.reading.guesses
        out.append(dict(image=sha256(u.glyph.rgba).hexdigest(), plane=sha256(wire).hexdigest()))
    return dict(items=n, checks=checks, max_abs=err, wall=seconds, planes=out)


def run(pin):
    start = time.perf_counter()
    cg = cpu()
    assert not any(f.exists() for f in (DECISION, OBS, STABLE))
    pins = checks()
    paths, doc = seal(pin)
    _, cal = selection(doc["pins"]["development"])
    name = doc["pins"]["selected"]
    chosen = cal["models"][name]
    fields, labels, group, marks = data()
    assert cal["source"] == marks
    source = next(v for v in load_rows(SEQUENCE, cal["predictions"]) if v["model"] == name)
    predicted = goal(source)
    output = []
    tests = {}
    small = {}
    dictionary = read(files("direct")[1])["dictionary"]
    assert dictionary["addresses"] + dictionary["atoms"] == dictionary["packed_bytes"]
    for key in GROUP:
        t = time.perf_counter()
        net = restore_net(key, paths[key])
        report, detail = apply(net, fields, labels, group)
        if key in ("direct", "refit"):
            assert stamp(net.names.numpy()) == dictionary["address_hash"]
        output.append(dict(model=key, **detail))
        small[key] = report
        if key == "direct":
            margin, matrix = safety(
                restore_net(name, paths["selected"]), net, fields, labels, predicted, goal(detail)
            )
        tests[key] = agree(net, fields, goal(detail), sha(paths[key]), report["threshold"], group)
        del net
        gc.collect()
        print(
            key,
            round(time.perf_counter() - t, 2),
            report["threshold"],
            [r["full_hits"] for r in report["records"].values()],
            tests[key]["max_abs"],
            flush=True,
        )
    assert seal(pin) == (paths, doc) and pins == checks()
    result = accept(chosen, small, dictionary)
    write(
        DECISION,
        dict(
            codes=pins,
            fit=pin,
            selected=name,
            small=small,
            safety=margin,
            comparison=tests,
            margin=save_rows(STABLE, matrix),
            records=save_rows(OBS, output),
            outcome=result,
            cost=receipt(cg, start),
        ),
    )
    frozen(sha(DECISION))
    print("sealed", sha(DECISION), result)


if __name__ == "__main__":
    run(*sys.argv[1:])
