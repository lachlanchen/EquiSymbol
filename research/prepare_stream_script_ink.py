"""Keep all earlier training images in place. Reserve only addresses and sample order."""

from __future__ import annotations
import sys
from hashlib import sha256
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

from research import prepare_stream_hands as source, paint_stream_reading_layer as plates
from radial.stream_reading_pixels import coarse
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

MATERIAL = "885b4d4f7e958b7bf5319703a009bc24a47a44bb9ce9a6701816220673ff57f2"
HISTORY = "e9ad593ec03f9cdf9f7aa41a579a4bfce0e1988fa6768632773a36eeaba891d4"
DESIGN = "e15636bb140162b50b37e4f786e42d51be67ef3895098f5b335e2a14d6e5dd17"
TYPE = "49cc9977112cbca6a262332f6601f216b73db9b1cdc6b86580b35989f12ee2d3"
HERE = source.HERE / "encoder"
PRIVATE = source.LOCAL / "encoder"
FOLDER = PRIVATE / "schedule"
OUT = HERE / "material.json"
SCRIPT = "research/prepare_stream_script_ink.py"
BATCH = 512
STEPS = 65536
SEED = 125400


def contract(rule):
    if (
        not __debug__
        or DESIGN != rule
        or sha(HERE / "design.md") != rule
        or sha(source.HERE / "verification.json") != HISTORY
    ):
        raise ValueError("Ink sources must follow the assessed continuation")
    assert source.verified(MATERIAL)["records"] == 938185
    plates.verify_plates(TYPE)
    return dict(
        design=rule,
        plates=TYPE,
        source=MATERIAL,
        baseline=HISTORY,
        code={
            p: sha(p)
            for p in (
                SCRIPT,
                source.SCRIPT,
                "research/paint_stream_reading_layer.py",
                "radial/stream_reading_pixels.py",
            )
        },
    )


def printed():
    for name, *_ in plates.TYPE:
        with np.load(plates.FOLDER / (name + ".npz"), allow_pickle=False) as batch:
            labels = batch["indices"]
            pixels = batch["pixels"]
            assert pixels.shape == (len(labels), 2, 48, 48)
            for i in range(0, len(labels), 2048):
                part = pixels[i : i + 2048]
                n = len(part)
                yield (
                    name,
                    labels[i : i + n],
                    np.concatenate(
                        [coarse(part[:, 0]).reshape(n, 256), part[:, 1].reshape(n, -1)], axis=-1
                    ),
                )


def shuffled(rng, indices, total):
    assert 0 < len(indices) <= total
    z = np.empty(total, dtype="<i4")
    for a in range(0, total, len(indices)):
        n = min(len(indices), total - a)
        z[a : a + n] = rng.permutation(indices)[:n]
    return z


def reserve(labels, styles, nsteps=STEPS, batch=BATCH):
    if len(styles) != len(labels) or batch % 8 or set(np.unique(styles)) != {0, 1, 2}:
        raise ValueError("Require print, handwriting and historical forms")
    rng = np.random.Generator(np.random.PCG64(SEED))
    paper, latin, old = [np.flatnonzero(styles == j).astype("<i4") for j in range(3)]
    w = batch // 8
    draws = np.empty((nsteps, batch), dtype="<i4")
    draws[:, : 2 * w] = shuffled(rng, paper, nsteps * 2 * w).reshape(nsteps, -1)
    draws[:, 2 * w : 4 * w] = shuffled(rng, latin, nsteps * 2 * w).reshape(nsteps, -1)
    draws[:, 4 * w : 7 * w] = shuffled(rng, old, nsteps * 3 * w).reshape(nsteps, -1)
    counts = np.bincount(labels[old])[labels[old]]
    weight = 1 / np.sqrt(counts.astype("f8"))
    draws[:, 7 * w :] = rng.choice(old, size=(nsteps, w), p=weight / weight.sum())
    return draws


def prepare(dest):
    raw, excluded, n = source.denied()
    assert n
    roster = np.memmap(source.FOLDER / "rows.bin", dtype=source.RECORD, mode="r")
    assert all(bytes(b) not in excluded for b in roster["sensor"]) and all(
        bytes(s) not in raw for s in roster["physical"]
    )
    assert set(np.unique(roster["family"])) == set(range(4))
    valid = []
    typed = []
    spec = {}
    content = sha256()
    for name, ids, planes in printed():
        flags = [sha256(s).digest() not in excluded for s in planes]
        spec.setdefault(name, [0, 0])
        spec[name][0] += len(ids)
        spec[name][1] += sum(flags)
        content.update(planes[flags].tobytes())
        valid.extend(flags)
        typed.extend(ids[flags])
    valid = np.array(valid, bool)
    origin = np.concatenate((1 + (roster["family"] != 0).astype("u1"), np.zeros(len(typed), "u1")))
    labels = np.concatenate((roster["label"], np.asarray(typed, dtype="<u2")))
    assert labels.max() < 34840 and set(np.unique(labels)) == set(range(34840))
    order = reserve(labels, origin)
    exposure = np.bincount(order.flatten(), minlength=len(labels))
    assert exposure.min() > 0
    total = [int(exposure[origin == k].sum()) for k in range(3)]
    assert total == [STEPS * 128, STEPS * 128, STEPS * 256]
    for name, obj in dict(approved=valid, labels=labels, styles=origin, order=order).items():
        np.save(dest / (name + ".npy"), obj, allow_pickle=False)
    return dict(
        excluded_comparison=n,
        print_by_face=spec,
        deleted=int((~valid).sum()),
        print_sha256=content.hexdigest(),
        count=len(labels),
        distinct=len(np.unique(labels)),
        materials=np.bincount(origin).tolist(),
        exposures=total,
        smallest=int(exposure.min()),
        largest=int(exposure.max()),
        seed=SEED,
        steps=STEPS,
        batch=BATCH,
    )


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Use the registered sampler")
    doc = read(OUT)
    assert doc["bindings"] == contract(DESIGN)
    assert doc["files"] == {p.name: sha(p) for p in FOLDER.iterdir()}
    assert doc["batch"] == BATCH and doc["steps"] == STEPS
    return doc


def main(pin):
    t = perf_counter()
    unit = cpu()
    if OUT.exists() or FOLDER.exists():
        raise ValueError("Keep the original schedule")
    fixed = contract(pin)
    PRIVATE.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=PRIVATE) as stage:
        path = Path(stage)
        meta = prepare(path)
        assert fixed == contract(pin)
        meta.update(
            files={p.name: sha(p) for p in path.iterdir()}, bindings=fixed, cost=receipt(unit, t)
        )
        path.rename(FOLDER)
    write(OUT, meta)
    print("terminal", sha(OUT), meta["materials"], meta["deleted"], meta["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
