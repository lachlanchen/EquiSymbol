"""Display a reader's chosen marks on one horizontal Chinese question sheet."""

import argparse
import json
import os
from io import BytesIO
from pathlib import Path
import torch
from PIL import Image
from equisymbol.ink_span.answer import Model
from equisymbol.quotes import verified, ROOT, WEIGHTS
from radial.stream_folio import png
from . import exchange, forms, runtime

AUDIT = "d2b8029bcfb284ae3aa746fcbd80fa3febdabed074ec832d5ae71f301d017dc5"


def restore(mode="shared", device="cpu", *, study=False):
    if mode not in ("shared", "repeat", "full"):
        raise ValueError("Unknown perspective")

    def get(name, digest):
        return verified("branch-reading", name, digest)

    end = get("recount", AUDIT)
    result = get("result", end["result"])
    if not end["confirmed"] or (not result["passed"] and not study):
        raise ValueError(
            "Research checkpoint. See the measured limitations and select --study to reproduce."
        )
    release = get("seal", result["seal"])
    write = get("write", release["write"])
    source = "full" if mode == "full" else "shared"
    cfg = get(source, write[source])
    course = get("course", cfg["course"])
    scanner = verified("ink-span", "scan", course["scan"])
    state = Model.restore(
        ROOT / "models/glyph-stream/ink-span/eye.safetensors",
        scanner["state"],
        WEIGHTS / "branch-reading" / (source + ".safetensors"),
        cfg["state"],
        device,
    )
    return runtime.Reader(state, mode), dict(
        arm=mode,
        reader=cfg["state"],
        eye=scanner["state"],
        audit=AUDIT,
        coefficients=cfg["total"],
        qualified=result["passed"],
        condition="research",
    )


def picture(source):
    raw = exchange.image_bytes(source, 24 << 20)
    with Image.open(BytesIO(raw)) as pic:
        if (
            pic.width * pic.height > 32000000
            or max(pic.size) > 16384
            or getattr(pic, "n_frames", 1) != 1
        ):
            raise ValueError("Use a single, smaller sheet")
        return pic.copy()


def respond(reader, spec, image, adapt, folder):
    folder = Path(folder)
    if folder.exists():
        raise ValueError("Choose a new output directory")
    answer, sheet = exchange.view(reader, image, adapt=adapt)
    folder.mkdir(parents=True, mode=0o700)
    files = {}

    def save(name, data):
        with (folder / name).open("xb") as out:
            out.write(data)
        files[name] = exchange.digest(data)

    if sheet is not None:
        save("sheet.json", json.dumps(sheet.geometry, sort_keys=True).encode())
        save("sheet.eqg", sheet.packet)
        save("page.png", png(sheet.page))
    if answer.payload is not None:
        save("answer.eqg", answer.payload)
        save("answer.png", answer.image)
    n = answer.record["choice"]
    log = answer.record | dict(
        ordinal=None if n is None else n + 1,
        reader=spec,
        adapted=adapt,
        files=dict(files),
    )
    save("reading.json", (json.dumps(log, indent=2, allow_nan=False) + "\n").encode())
    return log


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--page",
        type=Path,
        help="One printed page, fields separated by two blank lines",
    )
    group.add_argument(
        "--stream", type=Path, help="Directory with sheet.json and sheet.eqg"
    )
    group.add_argument("--passage")
    parser.add_argument("--question")
    parser.add_argument("--option", action="append", help="Repeat two to six times")
    parser.add_argument("--face", choices=("square", "proportional"), default="square")
    parser.add_argument(
        "--screen",
        action="store_true",
        help="Experimental. Detect line height in a clean screen capture.",
    )
    parser.add_argument("--arm", choices=("full", "repeat", "shared"), default="shared")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--study",
        action="store_true",
        help="Allow a research comparison that missed its criterion",
    )
    options = parser.parse_args(args)
    os.umask(0o077)
    torch.set_num_threads(1)
    if options.passage is not None:
        if not options.question or not options.option or options.screen:
            parser.error(
                "Pass --question and repeated --option with --passage. Use --screen with an image."
            )
        page, _ = forms.print_page(
            [options.passage, options.question, *options.option],
            int(options.face == "proportional"),
        )
    else:
        if options.option or options.question or options.face != "square":
            parser.error("All fields must already be on the supplied sheet")
        page = (
            exchange.unpack(options.stream).page
            if options.stream
            else picture(options.page)
        )
    if options.out.exists():
        parser.error("Choose a new output directory")
    engine, details = restore(options.arm, options.device, study=options.study)
    status = respond(engine, details, page, options.screen, options.out)
    print(
        json.dumps(
            {k: status[k] for k in ("ordinal", "stop", "scores", "tie", "files")}
        )
    )


if __name__ == "__main__":
    main()
