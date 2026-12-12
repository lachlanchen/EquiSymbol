"""Keep raw and learned images separate for every proposed sign on a full rubbing."""

from time import perf_counter
from zipfile import ZIP_STORED, ZipFile
import sys
import numpy as np

from research.emit_stream_consensus import OUT as PUBLIC, TEMP as ROOT, restore
from research.emit_stream_whole_drawing import (
    Tracer,
    patch,
    spots,
    surface,
    images,
    admits,
    donors,
    carry,
    cpu,
    receipt,
    sha,
    write,
    admitted,
    threshold,
    select_field,
    PANELS,
    stamp,
)

OUT = PUBLIC / "traces"
WORK = ROOT / "traces"
PLAN = "91c0da2dab5e0ca8a4f2743cc7878ad15273711146322c2f809dc2315b2f7c2a"
OPTICS = "be05014bbcf77b9f0fcc9bb57c639b93f8e01123014d251ada443530205d829f"
TRACER = "83e3b5a91f8a8468a5d25950fe4c9fa813a059962b362dd18f2612f4cfb7a9fd"
FREEZE = OUT / "freeze.json"


def paths(part):
    if part not in PANELS:
        raise KeyError(part)
    return WORK / (part + ".zip"), WORK / (part + ".npz")


def keys():
    return {
        file: sha(file)
        for file in (
            "research/emit_stream_whole_drawing.py",
            "research/emit_stream_consensus_drawing.py",
            "research/emit_stream_tracing.py",
            "radial/stream_tracing.py",
            "radial/stream_locator.py",
            "radial/stream_folio.py",
        )
    }


def draw(part, info, data, engine, method):
    start = perf_counter()
    files, arrays = paths(part)
    drawings = []
    controls = []
    sizes = []
    frames = 0
    model_time = 0.0
    with ZipFile(files, "x", compression=ZIP_STORED) as out:
        for j, ((row, pic), output) in enumerate(zip(images(info, part), data, strict=True)):
            cells = spots(output["camera"])
            original = surface(pic, cells)
            sizes.append(len(original))
            if (
                row != output["sample"]
                or admits(cells) != output["admitted"]
                or original.fingerprint != output["camera"]["original"]
            ):
                raise ValueError("proposal identity")
            if not sizes[-1]:
                continue
            before = perf_counter()
            answer = engine.predict(original)
            model_time += perf_counter() - before
            if answer.original.fingerprint != original.fingerprint:
                raise ValueError("altered original")
            black = np.stack([v.pixels()[:, :, 0] == 0 for v in answer.output.cells])
            cutoff = answer.cutoff
            assert len(black) == len(original) and np.array_equal(
                black, answer.logits >= np.log(cutoff / (1 - cutoff))
            )
            drawings.append(black)
            x = np.stack([patch(c) for c in original.cells])
            controls.append(threshold(select_field(x, method["plane"]), method["q"], method["flip"]))
            frames += carry(out, "original", j, original) + carry(out, "prediction", j, answer.output)
            if (j + 1) % 200 == 0:
                print(part, j + 1, sum(sizes), round(perf_counter() - start, 2), flush=True)
    mask = np.concatenate(drawings)
    with arrays.open("xb") as handle:
        np.savez_compressed(
            handle,
            brush=mask,
            base=np.concatenate(controls),
            counts=np.asarray(sizes),
            donor=donors(sizes),
        )
    return dict(
        pieces=len(sizes),
        cells=len(mask),
        frames=frames,
        original_and_prediction=sha(files),
        arrays=sha(arrays),
        ink=stamp(mask),
        seconds=perf_counter() - start,
        model=model_time,
    )


def main(camera, model):
    start = perf_counter()
    cg = cpu()
    if camera != OPTICS or model != TRACER or sha(OUT / "plan.md") != PLAN or FREEZE.exists():
        raise ValueError("check release")
    info, records = restore(camera)
    WORK.mkdir(parents=True, exist_ok=True)
    fit, method = admitted(model)
    engine = Tracer.load(model)
    stats = {k: draw(k, info, records[k], engine, method) for k in PANELS}
    write(
        FREEZE,
        dict(
            plan=PLAN,
            code=keys(),
            camera=camera,
            fit=model,
            cutoff=fit["chosen"]["cutoff"],
            panels=stats,
            resources=receipt(cg, start),
        ),
    )
    print(sha(FREEZE), stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
