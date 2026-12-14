"""Extract ordered, original glyph images with a learned single, line and page camera."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import capture_marks as prior
from . import stream_mark_pitch as pitch
from .stream_selection_base import ROOT, asset

DECISION = "b41844c190ffadf082cc482d63e68e82c6b92153c1d75374e5148613ffa664a2"
SOURCE = prior.SOURCE / "pitch"


def admissible(r):
    if r.get("eligible") is not True or set(r["checks"]) != {"repeat", "additional", "unassigned"}:
        return False
    keys = {
        "pair",
        "squeezed",
        "long",
        "native",
        "variable",
        "aspect",
        "whole",
        "pages",
        "accepted_reconstructed",
        "singles",
    }
    for tag, c in r["checks"].items():
        rules = c["pitch"]
        if not keys.issubset(rules) or not all(value is True for value in rules.values()):
            return False
        if tag == "repeat" and rules.get("book") is not True:
            return False
    return set(r["pages"]) == {"page", "paragraph", "book"} and all(
        b["pitch"] == 0 for b in r["pages"].values()
    )


def load(*, root=ROOT, device="cpu", research=False):
    root = Path(root).resolve()
    if not DECISION:
        raise ValueError("Awaiting evaluation of the camera")

    def record(name, key):
        return json.loads(asset(root, SOURCE / (name + ".json"), key).read_bytes())

    result = record("result", DECISION)
    if not research and not admissible(result):
        raise ValueError("This camera is experimental. Use --research or choose an earlier layer.")
    release = record("freeze", result["freeze"])["bindings"]
    info = record("inputs", result["input"])["bindings"]
    if not (
        info["prior"] == result["prior"] == prior.DECISION
        and result["input"] == release["inputs"]
        and info["emitted"] == release["prior"]
        and info["fit"] == release["fit"]["model"] == result["model"]
    ):
        raise ValueError("Inconsistent line calibration")
    for filename, key in info["files"].items():
        if filename.startswith("radial/"):
            asset(root, filename, key)
    camera = prior.load(root=root, device=device, research=True)
    reader = camera.reader.reader
    if reader.digest != release["fit"]["weight"] or reader.threshold != release["fit"]["calibrated"]:
        raise ValueError("Inconsistent line reader")
    return pitch.mount(camera, reader)


def main(argv=None):
    import torch
    import cv2
    from .stream_selection_base import lexicon

    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("image", type=Path)
    a.add_argument("--eqg", action="store_true", help="Additionally save a reversible EquiSymbol stream")
    a.add_argument("--research", action="store_true", help="Allow a guarded research camera")
    a.add_argument("--output", required=True, type=Path)
    args = a.parse_args(argv)
    if not args.image.is_file() or not 0 < args.image.stat().st_size <= 24 << 20:
        a.error("Supply a still picture of at most 24 MiB")
    if args.output.exists():
        a.error("Use a new output directory")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    camera = load(research=args.research)
    data, info = prior.capture(camera, args.image.read_bytes(), joint=lexicon()[1] if args.eqg else None)
    info.update(underlying_release=info["release"], release=DECISION, explicit_research=args.research)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as name:
        folder = Path(name) / "run"
        folder.mkdir(mode=0o700)
        for k, b in data.items():
            (folder / k).write_bytes(b)
        (folder / "capture.json").write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
        folder.rename(args.output)
    frame = info["frame"]
    print(
        json.dumps(dict(mode=frame["mode"], cells=frame["stop"], lossless_partition=info["reassembled"]))
    )


if __name__ == "__main__":
    main()
