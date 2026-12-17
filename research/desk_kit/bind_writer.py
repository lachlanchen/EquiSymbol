"""Install a measured book composer as an explicit mode of the common desk."""

import os
from pathlib import Path
import sys

from equisymbol.book_study import TITLES
from equisymbol.measured_ink import OPTICAL
from research.stream_legend import read, write, sha
from research.glyph_composition import learn, response_time, result, source

OUT = source.HOME / "manifest.json"


def settings(decision, timing):
    """The faster implementation must have its own byte-level evidence."""
    if not all(decision[k] for k in ("practical_parity", "grouping_advantage")):
        raise ValueError("Retain the earlier system. The new illustrated writer did not qualify.")
    if timing["adopt"] is False:
        return "ordinary"
    speed = timing["execution"]
    if (
        timing["adopt"] is not True
        or not speed["steady"]
        or not speed["faster"]
        or timing["comparison"]["changed"] != 0
    ):
        raise ValueError("Inconsistent incremental execution record")
    return "incremental"


def linked(path, pin):
    if not pin or sha(path) != pin:
        raise ValueError("Check the book writer asset " + os.fspath(path))
    path = Path(path).resolve().relative_to(OUT.parent.resolve())
    return {"path": str(path), "sha256": pin}


def build(score, speed):
    measured = response_time.OUT
    if not speed or sha(measured) != speed or not score or sha(result.OUT) != score:
        raise ValueError("Supply both independently verified result digests")
    report = read(measured)
    if (
        report["result"] != score
        or report["access"] != response_time.OPENING
        or any(sha(path) != pin for path, pin in report["code"].items())
    ):
        raise ValueError("The speed measurement must use this writer")
    decision = read(result.OUT)["decision"]
    execution = settings(decision, report)
    hashes = response_time.require(score)
    label, directory = learn.paths("combined")
    if sha(label) != hashes["combined"] or sha(source.NOTE) != learn.TRAIN:
        raise ValueError("Wrong fit")
    if sha(TITLES[0]) != TITLES[1] or sha(response_time.timing.OPTICS) != OPTICAL:
        raise ValueError("Check the existing title and optical models")
    return {
        "format": "equisymbol.strips.v1",
        "titles": TITLES[1],
        "table": OPTICAL,
        "execution": execution,
        "scope": "Illustrated dictionary replies within 4,096 input marks and 64 decisions",
        "files": {
            "weights": linked(directory / "weights.safetensors", read(label)["weights"]),
            "literals": linked(source.DATA / "pixels.npy", read(source.NOTE)["files"]["pixels.npy"]),
        },
        "binding": {
            "assessment": score,
            "timing": speed,
            "training": learn.TRAIN,
            "fit": hashes["combined"],
        },
        "decisions": decision,
    }


def main(score, speed):
    if not __debug__ or OUT.exists():
        raise ValueError("Use a new destination with checks enabled")
    spec = build(score, speed)
    write(OUT, spec)
    assert read(OUT) == spec
    print("writer", spec["execution"], OUT, sha(OUT))


if __name__ == "__main__":
    main(*sys.argv[1:])
