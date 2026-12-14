"""Read a still image as a page, one whole drawing or a line of marks."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .stream_mark_line import mount
from .stream_one_sign import original
from .stream_run_camera import Reader, join
from .stream_selection_base import asset, ROOT
from .stream_sign_sensor import load as single


SOURCE = Path("evidence/stream-v1/open-print/one-sign/layout/crossings/runs/orientation/")
PARAMETERS = Path(
    ".local/stream-v1/open-print/one-sign/layout/crossings/runs/orientation/camera.safetensors"
)
DECISION = "f68d9fbb7cd758effb5f71f5975d7bb285b9887de7b619088152a83689cd6eda"


def admissible(record):
    """Check both independent cohorts. This decision affects page routing."""
    checks = record["checks"]
    return (
        record["admission"] is True
        and record["eligible"] is True
        and set(checks) == {"repeat", "additional"}
        and all(
            set(c["checked"])
            >= {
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
            and all(t is True for t in c["checked"].values())
            for c in checks.values()
        )
        and checks["repeat"]["checked"].get("book") is True
    )


def load(*, root=ROOT, device="cpu", research=False):
    """Open the signed crossing-guarded camera only if it passed, or explicitly for research."""
    root = Path(root).resolve()
    if not DECISION:
        raise ValueError("Missing signed camera comparison")
    grade = json.loads(asset(root, SOURCE / "result.json", DECISION).read_bytes())
    if not admissible(grade) and not research:
        raise ValueError(
            "The line comparison failed. Keep the general camera or explicitly request research mode."
        )
    frozen = json.loads(asset(root, SOURCE / "freeze.json", grade["freeze"]).read_bytes())["bindings"]
    fit = json.loads(asset(root, SOURCE / "fit.json", grade["model"]).read_bytes())
    if (
        grade["model"] != frozen["model"]
        or grade["input"] != frozen["examples"]
        or fit["weights"] != frozen["weight"]
        or fit["calibration"]["threshold"] != frozen["calibrated"]
        or fit["bindings"]["examples"] != grade["input"]
    ):
        raise ValueError("Mismatched camera release")
    for name, pin in frozen["code"].items():
        if name.startswith("radial/"):
            asset(root, name, pin)
    old = single(root=root, device=device, decision=frozen["initial"])
    if (old.sensor.weight_sha, old.release, old.limit) != (
        frozen["single"],
        frozen["page"],
        frozen["veto"],
    ):
        raise ValueError("Changed first or fallback decision")
    reader = Reader.open(
        asset(root, PARAMETERS, fit["weights"]), fit["weights"], frozen["calibrated"], device=device
    )
    return mount(old, reader)


def capture(layer, raw, *, joint=None):
    """The serialized image stream contains no proposed character identities."""
    from .stream_ink_sheet import sheet, unpack
    from .stream_folio import png

    doc = layer.inspect(raw)
    record = doc.index[0]
    cells = doc.visual
    data = {"stream.html": sheet(cells)}
    if unpack(data["stream.html"]).fingerprint != cells.fingerprint:
        raise ArithmeticError("Picture sheet changed the line")
    if joint is not None:
        from .stream_exchange import dumps, loads

        data["stream.eqg"] = dumps(joint.encode(cells))
        if joint.read(loads(data["stream.eqg"], joint)).cells.fingerprint != cells.fingerprint:
            raise ArithmeticError("Symbol stream changed the line")
    back = None
    if record["mode"] in ("whole", "run"):
        back = (
            join(cells, record["run_axis"] == 1)
            if record["mode"] == "run"
            else cells.cells[0].original()
        )
        photo = original(raw)
        if photo.size != back.size or photo.tobytes() != back.tobytes():
            raise ArithmeticError("Reassembled mark pixels differ")
        data["reassembled.png"] = png(back)
    for n, g in enumerate(cells.cells):
        data[f"{n:04}.png"] = png(g.original())
    info = dict(
        release=DECISION,
        frame=record,
        reassembled=back is not None,
        input_sha256=sha256(raw).hexdigest(),
        files={name: sha256(b).hexdigest() for name, b in data.items()},
    )
    return data, info


def main(argv=None):
    import cv2
    import torch

    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("image", type=Path)
    a.add_argument("--output", type=Path, required=True, help="New directory")
    a.add_argument(
        "--research",
        action="store_true",
        help="Allow a comparison camera even if its general adoption criteria failed",
    )
    a.add_argument("--eqg", action="store_true", help="Also save a reversible EquiSymbol stream")
    args = a.parse_args(argv)
    if not args.image.is_file() or not 0 < args.image.stat().st_size <= 24 << 20:
        a.error("Supply a still picture of at most 24 MiB")
    dest = args.output
    if dest.exists():
        a.error("Choose a new destination")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    from .stream_selection_base import lexicon

    layer = load(research=args.research)
    data, info = capture(layer, args.image.read_bytes(), joint=lexicon()[1] if args.eqg else None)
    info["explicit_research"] = args.research
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as t:
        out = Path(t) / "capture"
        out.mkdir(mode=0o700)
        for f, b in data.items():
            (out / f).write_bytes(b)
        (out / "capture.json").write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
        out.rename(dest)
    print(
        json.dumps(
            {
                "mode": info["frame"]["mode"],
                "cells": info["frame"]["stop"],
                "lossless_partition": info["reassembled"],
            }
        )
    )


if __name__ == "__main__":
    main()
