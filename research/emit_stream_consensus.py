"""Unlabelled complete plate outputs with a common detail trigger."""

from collections import Counter
import os
import sys
import time
import cv2

from radial.stream_plate_consensus import ConsensusCamera
from radial.stream_rubbing_camera import admits
from research.choose_stream_consensus import OUT, TEMP, config, setup, job, sha, verify, write
from research.emit_stream_plate_scale import (
    PANELS,
    restore as reference,
    FROZEN as BASE,
    images,
    portable,
)
from research.stream_exam_kit import save_rows, load_rows

FROZEN = OUT / "freeze.json"
PREVIOUS = "ab3a3d111969bb24000a991b30590fc9af0bfb7fbcdab0bf69cf5d71d281cbb5"


def binding():
    return {
        p: sha(p)
        for p in (
            "research/emit_stream_plate_scale.py",
            "research/emit_stream_consensus.py",
            "research/emit_stream_rubbing_camera.py",
            "research/stream_exam_kit.py",
            "research/grade_stream_rubbing_camera.py",
        )
    }


def path(k):
    if k not in PANELS:
        raise ValueError("collection mismatch")
    return TEMP / (k + ".jsonl.gz")


def emit(camera, part, info, scale, original):
    counts = Counter()
    start = time.monotonic()

    def rows():
        for idx, ((row, im), prev, first) in enumerate(
            zip(images(info, part), scale, original, strict=True)
        ):
            if row != prev["sample"] or row != first["sample"]:
                raise ValueError("source drift")
            t = time.monotonic()
            answers, detail = camera.propose(im)
            cost = time.monotonic() - t
            result = portable(im, answers)
            if (
                detail != prev["detail"]
                or not detail
                and result["original"] != first["camera"]["original"]
            ):
                raise ValueError("different trigger or changed first path")
            counts["pieces"] += 1
            counts["detailed"] += int(detail)
            counts["regions"] += len(answers)
            if (idx + 1) % 100 == 0:
                print(part, idx + 1, counts, round(time.monotonic() - start, 2), flush=True)
            yield dict(
                sample=row,
                size=im.size,
                camera=result,
                detail=detail,
                admitted=admits(answers),
                seconds=cost,
            )

    digest = save_rows(path(part), rows())
    return dict(rows=digest, counts=counts, seconds=time.monotonic() - start)


def main(selection):
    start = time.monotonic()
    if FROZEN.exists():
        raise ValueError("retained freeze")
    cv2.setNumThreads(1)
    policy = config(selection)
    info, scale, original = reference(PREVIOUS)
    with job(0.40) as owner:
        engine = ConsensusCamera(setup(owner.device), policy)
        parts = {k: emit(engine, k, info, scale[k], original[k]) for k in PANELS}
        use = owner.usage()
    write(
        FROZEN,
        dict(
            invocation=os.environ.get("INVOCATION_ID"),
            selection=selection,
            code=binding(),
            previous=PREVIOUS,
            parts=parts,
            gpu=use,
            seconds=time.monotonic() - start,
        ),
    )
    print(sha(FROZEN), use)


def restore(pin):
    release = verify(FROZEN, pin)
    if binding() != release["code"] or release["previous"] != PREVIOUS or sha(BASE) != PREVIOUS:
        raise ValueError("changed release")
    config(release["selection"])
    info, scale, _ = reference(PREVIOUS)
    records = {}
    for part in PANELS:
        data = list(load_rows(path(part), release["parts"][part]["rows"]))
        if [v["sample"] for v in data] != [v["sample"] for v in scale[part]]:
            raise ValueError("source order")
        records[part] = data
    return info, records


if __name__ == "__main__":
    main(*sys.argv[1:])
