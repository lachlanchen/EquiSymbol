"""Restore frozen camera proposals and draw every crop before opening any references."""

from __future__ import annotations
import sys
import time
from zipfile import ZipFile
import numpy as np

from radial.stream_tracing import Tracer, patch
from radial.stream_folio import Folio
from research.grade_stream_rubbing_camera import released, spots, images, surface, admits
from research.stream_rubbings import PUBLIC, ROOT, verify, write, sha, receipt, cpu
from research.emit_stream_tracing import admitted, threshold, select_field, PANELS, stamp
from research.emit_stream_rubbing_camera import FROZEN

TEMP = ROOT / "drawing"
OUT = PUBLIC / "drawing"
PLAN = "d67ecff97354267fae880b0f314a157629f955b823fcc38d2ac2ac34704872d7"
FREEZE = OUT / "freeze.json"


def bindings():
    return {
        p: sha(p)
        for p in (
            "research/emit_stream_whole_drawing.py",
            "research/grade_stream_rubbing_camera.py",
            "radial/stream_tracing.py",
            "research/emit_stream_tracing.py",
            "radial/stream_locator.py",
            "radial/stream_folio.py",
        )
    }


def files(part):
    if part not in PANELS:
        raise KeyError(part)
    return TEMP / (part + ".zip"), TEMP / (part + ".npz")


def donors(counts):
    starts = np.cumsum([0] + list(counts))
    if np.count_nonzero(counts) < 2:
        raise ValueError("need two nonempty pieces")
    target = []
    for j, n in enumerate(counts):
        if not n:
            continue
        k = (j + 1) % len(counts)
        while not counts[k]:
            k = (k + 1) % len(counts)
        target.extend(int(starts[k] + i % counts[k]) for i in range(n))
    return np.asarray(target, dtype=np.int64)


def carry(z, kind, ordinal, folio):
    raw = list(folio.pages()) if len(folio) else []
    if raw and Folio.join(raw).fingerprint != folio.fingerprint:
        raise ValueError("changed glyphs")
    for i, b in enumerate(raw):
        z.writestr(f"{kind}/{ordinal}/{i}.png", b)
    return len(raw)


def draw_one(part, info, records, engine, method):
    photo, store = files(part)
    start = time.perf_counter()
    lengths = []
    masks = []
    baseline = []
    seconds = 0.0
    frames = 0
    with ZipFile(photo, "x") as out:
        for j, ((row, img), previous) in enumerate(zip(images(info, part), records, strict=True)):
            rects = spots(previous["camera"])
            crop = surface(img, rects)
            if (
                crop.fingerprint != previous["camera"]["original"]
                or previous["sample"] != row
                or admits(rects) != previous["admitted"]
            ):
                raise ValueError("different proposals")
            lengths.append(len(crop))
            if not len(crop):
                continue
            before = time.perf_counter()
            drawing = engine.predict(crop)
            seconds += time.perf_counter() - before
            if drawing.original.fingerprint != crop.fingerprint:
                raise ValueError("changed crop")
            strokes = np.stack([v.pixels()[:, :, 0] == 0 for v in drawing.output.cells])
            if not np.array_equal(
                strokes, drawing.logits >= np.log(drawing.cutoff / (1.0 - drawing.cutoff))
            ):
                raise ValueError("ink mask changed")
            masks.append(strokes)
            original = np.stack([patch(c) for c in crop.cells])
            base = threshold(select_field(original, method["plane"]), method["q"], method["flip"])
            baseline.append(base)
            frames += carry(out, "original", j, crop) + carry(out, "prediction", j, drawing.output)
            if (j + 1) % 100 == 0:
                print(part, j + 1, sum(lengths), round(time.perf_counter() - start, 2), flush=True)
    choices = np.concatenate(masks)
    with store.open("xb") as h:
        np.savez_compressed(
            h,
            brush=choices,
            base=np.concatenate(baseline),
            counts=np.array(lengths),
            donor=donors(lengths),
        )
    return dict(
        pieces=len(lengths),
        proposals=sum(lengths),
        empty=lengths.count(0),
        frames=frames,
        arrays=sha(store),
        original_and_predictions=sha(photo),
        mask=stamp(choices),
        draw_seconds=seconds,
        seconds=time.perf_counter() - start,
    )


def main(camera, tracer):
    cg = cpu()
    start = time.perf_counter()
    if FREEZE.exists() or sha(OUT / "plan.md") != PLAN:
        raise ValueError("wrong run")
    TEMP.mkdir(exist_ok=True, parents=True)
    info, records = released(camera)
    fit, method = admitted(tracer)
    engine = Tracer.load(tracer)
    if (
        verify(FROZEN, camera)["fit"]
        != "9007beb29b5c3336aef73722e88271beb5a019026c0e1591aad15b4f561309cc"
        or tracer != "83e3b5a91f8a8468a5d25950fe4c9fa813a059962b362dd18f2612f4cfb7a9fd"
    ):
        raise ValueError("unexpected release")
    results = {k: draw_one(k, info, records[k], engine, method) for k in PANELS}
    write(
        FREEZE,
        dict(
            plan=PLAN,
            implementation=bindings(),
            camera=camera,
            tracer=tracer,
            cutoff=fit["chosen"]["cutoff"],
            results=results,
            resources=receipt(cg, start),
        ),
    )
    print(sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
