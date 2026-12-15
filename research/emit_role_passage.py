"""Use the fixed book direction on every legal address of a frozen visual reader."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from time import perf_counter
from zipfile import ZipFile
import shutil
import sys

import torch
import numpy as np
from radial.ilm import contrast, ink, paired, orient
from research import emit_stream_parallel as basis, emit_ilm_role as earlier
from research.ilm_biography_data import check, unpack, pack, read, write, sha

root = earlier.data
LOCAL = root.LOCAL / "passage"
PUBLIC = root.PUBLIC / "passage"
FINAL = PUBLIC / "freeze.json"
LEDGER = LOCAL / "answers.gz"
LOGITS = LOCAL / "contrast.f64"
PAGES = LOCAL / "pages.zip"
NAMES = earlier.ITEMS
optics = earlier.book.optics


def setup(plan, terminal, archive):
    check(__debug__ and sha(PUBLIC / "protocol.md") == plan, "plan")
    earlier.jobs.terminal(terminal)
    info, records = basis.recorded(archive)
    reader = root.bindings()[str(root.WEIGHT)]
    cfg = dict(
        plan=plan,
        terminal=terminal,
        archive=archive,
        reader=reader,
        code={
            m: sha(f)
            for m, f in {
                "emit": __file__,
                "archive": basis.__file__,
                "role": earlier.__file__,
                "eye": paired.__file__,
                "directions": orient.__file__,
                "measure": ink.__file__,
                "operation": contrast.__file__,
            }.items()
        },
        names=list(NAMES),
        gain=contrast.GAIN,
        limit=contrast.LIMIT,
    )
    return cfg, info, records


def load(cfg):
    reader = paired.Reader.load(root.WEIGHT, cfg["reader"])
    models = earlier.sensors(reader)
    scale = models[0].compass.scale.numpy()
    check(
        len(models) == 6 and all(np.array_equal(scale, m.compass.scale.numpy()) for m in models),
        "fixed whitening",
    )
    return reader.model.visual.eval(), models, scale


@lru_cache(12288)
def small(glyph):
    return ink.measure(glyph)[:256]


def matrix(x):
    return torch.from_numpy(np.stack([small(c) for c in x.cells]))


def inputs(rows):
    with (basis.DEST / "more.logits").open("rb") as f:
        for r, (s, q, p) in zip(rows, basis.requests(), strict=True):
            check(all(r[k] == v for k, v in s.items()), "archived request")
            b = f.read(len(p) * 96 * 4)
            check(sha256(b).hexdigest() == r["scores"]["more"], "archived scores")
            yield s, q, p, np.frombuffer(b, "<f4").reshape(len(p), 96), r["arms"]["more"]
        check(not f.read(1), "archive exhausted")


def stamp(b):
    return sha256(b).hexdigest()


def applied(tape, seen, p, out):
    strip = p.take(range(out["left"], out["right"]))
    digest = strip.fingerprint
    if digest not in seen:
        payload = strip.framed()
        seen[digest] = stamp(payload)
        tape.writestr(seen[digest] + ".png", payload)
    return dict(**out, sha256=digest, png=seen[digest], stop="edge")


def run(cfg, rows, counts, watch):
    eye, models, scale = load(cfg)
    seen = {}
    with LOGITS.open("xb") as file, ZipFile(PAGES, "x") as store:
        for s, q, p, z, prev in inputs(rows):
            t = perf_counter()
            h, m = orient.features(eye, matrix(p))
            count = len(contrast.addresses(len(p))[0])
            hidden = s["view"] == "erased"
            if hidden:
                predicted = np.zeros((len(models), 64), np.float32)
                extra = np.zeros((count, len(models)), np.float64)
                raw = b""
                counts["erased"] += 1
            else:
                obs = matrix(q)
                predicted = torch.stack([model.predict(obs) for model in models]).numpy()
                extra = contrast.adjustments(h.numpy(), m.numpy(), scale, predicted)
                raw = extra.astype("<f8", copy=False).tobytes()
                counts["computed"] += count * len(models)
                counts["evaluated_addresses"] += count
            watch["extra"] += perf_counter() - t
            file.write(raw)
            t = perf_counter()
            ref = contrast.select(z, np.zeros(count))
            check(all(prev[k] == ref[k] for k in ("left", "right")), "same base mode")
            check(abs(prev["probability"] - ref["probability"]) < 1e-5, "same base probability")
            out = {"original": applied(store, seen, p, ref)}
            for i, name in enumerate(NAMES):
                out[name] = applied(store, seen, p, contrast.select(z, extra[:, i]))
                if hidden:
                    check(out[name] == out["original"], "unchanged when erased")
            watch["select_and_render"] += perf_counter() - t
            counts.update(rows=1, legal=count, outputs=len(models) * 1, bytes=len(raw))
            if counts["rows"] % 500 == 0:
                print("issued", counts["rows"], s["section"], counts["bytes"], flush=True)
            yield dict(
                request=s,
                answers=out,
                directions=stamp(predicted.astype("<f4").tobytes()),
                choices=count,
                bytes=len(raw),
                scores=stamp(raw),
            )
    counts["images"] = len(seen)
    check(counts["rows"] == 6752 and counts["outputs"] == 40512, "complete roster")


def files():
    return {f.name: sha(f) for f in (LEDGER, LOGITS, PAGES)}


def replay(pin):
    check(sha(FINAL) == pin, "frozen answers")
    result = read(FINAL)
    c = result["config"]
    cfg, info, rows = setup(c["plan"], c["terminal"], c["archive"])
    check(c == cfg and files() == result["files"], "release bindings")
    return result, info, rows


def scored(rows):
    with LOGITS.open("rb") as f:
        for r, (s, q, p, z, prev) in zip(unpack(LEDGER), inputs(rows), strict=True):
            check(r["request"] == s, "same request")
            n = r["choices"]
            size = 0 if s["view"] == "erased" else n * len(NAMES) * 8
            check(r["bytes"] == size, "offset")
            b = f.read(size)
            check(stamp(b) == r["scores"], "complete archived array")
            e = (
                np.frombuffer(b, "<f8").reshape(n, len(NAMES))
                if size
                else np.zeros((n, len(NAMES)), np.float64)
            )
            yield r, s, q, p, z, prev, e
        check(not f.read(1), "all shifts consumed")


@torch.inference_mode()
def main(plan, terminal, archive):
    start = optics.begin()
    torch.set_num_threads(1)
    cfg, info, rows = setup(plan, terminal, archive)
    check(not FINAL.exists() and not LOCAL.exists(), "unopened")
    check(shutil.disk_usage(root.LOCAL).free > 24 * 2**30, "disk")
    counts = Counter()
    watch = Counter()
    LOCAL.mkdir(parents=True)
    pack(LEDGER, run(cfg, rows, counts, watch))
    result = dict(config=cfg, files=files(), counts=counts, clock=watch, cost=optics.cost(start, 10800))
    write(FINAL, result)
    print(sha(FINAL), counts, watch)


if __name__ == "__main__":
    main(*sys.argv[1:])
