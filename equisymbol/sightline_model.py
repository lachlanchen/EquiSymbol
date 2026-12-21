"""Ask a question, read a photographed page or return an illustrated choice.

One optional adaptation stays attached to the same reader until it closes.
Only published, checked weight files may be loaded. Start with --serve to edit
an input and read the model's unmodified writing in a local browser.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
from time import perf_counter

from . import sightline
from .reading import Segment, file_input
from .visual_dialogue import foveal, network, reading_field
from .visual_dialogue.shared_reader import MEASUREMENTS, Reader, illustrated_edition

# Terminal production receipts are pinned here only after independent checks.
# No policy applied to the original is implicitly transferred to another model.
ROOT = Path("models/glyph-stream")
ADAPTATIONS = {
    "answer": (
        "44c80d70fb70ce65ad2e5b4c099b70c49833d3c56d8414c2b0c181a340fc54aa",
        12124160,
    ),
    "shuffle": (
        "61f39d6682e6ee3a58c58cd74e399c09dc23f13e9250dc033cd5da7200969144",
        12124160,
    ),
    "ink": (
        "8e5a4e23113bf21106c5bf0b19116783b464d969502a946f2800d53644bb5acf",
        12124160,
    ),
}
FIELD = None
APPROVED = ()


def require(path, pin):
    if (
        not path.is_file()
        or len(pin) != 64
        or hashlib.sha256(path.read_bytes()).hexdigest() != pin
    ):
        raise ValueError(f"Expected the published weights at {path}")
    return str(path)


def restore(base, arm):
    if arm == "original":
        return None, None
    try:
        pin, params = ADAPTATIONS[arm]
    except KeyError:
        raise ValueError("Unknown or unpublished adaptation") from None
    from safetensors.torch import load_file
    import torch

    delta = network.Update(base.net.model)
    data = load_file(require(ROOT / "ink-prediction" / (arm + ".safetensors"), pin))
    spec = delta.state_dict()
    if (
        data.keys() != spec.keys()
        or sum(x.numel() for x in data.values()) != params
        or any(
            x.shape != spec[k].shape
            or x.dtype != torch.float32
            or not x.isfinite().all()
            for k, x in data.items()
        )
    ):
        raise ValueError("Incompatible visual adaptation")
    delta.load_state_dict(data, strict=True)
    return delta.eval().requires_grad_(False).to(base.net.device), pin


@contextmanager
def armed(base, arm="original"):
    """Make the adaptation and the chosen views explicit in every reply."""
    delta, pin = restore(base, arm)
    modes = APPROVED if arm == "original" else ()
    theta = None
    if modes:
        path = require(ROOT / "reading-field" / "8b.safetensors", FIELD)
        theta = reading_field.parameters(path, "8b", base.net.device)["field"]
    about = dict(base.about)
    count = dict(about["components"])
    count["location"] = 0 if theta is None else theta.numel()
    count["adaptation"] = (
        0 if delta is None else sum(p.numel() for p in delta.parameters())
    )
    about.update(
        model="sightline",
        arm=arm,
        adapter_sha256=pin,
        spatial=FIELD if modes else None,
        components=count,
        parameters=sum(count.values()),
        backbone=base.about["source"],
    )
    if delta is not None:
        about["source"] += f" + {arm} (research)"
    with delta.apply_to(base.net.model) if delta is not None else nullcontext():
        reader = Reader(
            base.net, base.proc, about, eye=base.camera.eye, field=theta, approved=modes
        )
        reader.lock = base.lock
        yield reader


@contextmanager
def opened(device="0", folder=None, *, arm="original"):
    if arm not in ("original", *ADAPTATIONS):
        raise ValueError("Unknown or unpublished adaptation")
    with sightline.opened(device, folder) as base, armed(base, arm) as reader:
        yield reader


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder")
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument(
        "--arm",
        choices=("original", *ADAPTATIONS),
        default="original",
        help="Use one model for the session. Any fitted branch is experimental.",
    )
    p.add_argument(
        "--serve", action="store_true", help="Interactive writing on loopback"
    )
    p.add_argument("--port", type=int)
    for opt in ("--text", "--tokens", "--glyphs", "--image"):
        p.add_argument(opt, dest="parts", action=Segment)
    page = p.add_mutually_exclusive_group()
    page.add_argument("--page", help="Image, .eqg packet or exported page directory")
    page.add_argument("--page-text")
    kind = p.add_mutually_exclusive_group()
    kind.add_argument(
        "--drawings",
        action="store_true",
        help="Read the question visually and return the sequence of original forms. Requires the separately supplied historical edition.",
    )
    kind.add_argument("--document", action="store_true")
    kind.add_argument(
        "--photo", action="store_true", help="Read with the scene projection"
    )
    kind.add_argument(
        "--choose",
        choices=MEASUREMENTS,
        help="Research mode. Return an actual drawing or phrase among four supplied options.",
    )
    p.add_argument(
        "--option",
        dest="alternatives",
        action=Segment,
        help="Text of one choice in order",
    )
    p.add_argument(
        "--option-file",
        dest="alternatives",
        action=Segment,
        help="An image, packet or page for one choice",
    )
    p.add_argument(
        "--sight",
        action="store_true",
        help="Print the question, even when exactly legible",
    )
    p.add_argument(
        "--phrase",
        action="store_true",
        help="Append the short-phrase request to an exactly readable photo question",
    )
    p.add_argument("--view", choices=tuple(foveal.UNIFORM) + APPROVED)
    p.add_argument("--limit", type=int)
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.serve:
        if any(
            (
                a.parts,
                a.page,
                a.page_text,
                a.out,
                a.choose,
                a.alternatives,
                a.sight,
                a.view,
                a.phrase,
                a.photo,
                a.document,
                a.limit is not None,
            )
        ):
            p.error("Enter your question in the browser when using --serve")
        if a.drawings and a.arm != "original":
            p.error("The illustrated edition requires the original reader")
        if a.port is not None and not 0 <= a.port <= 65535:
            p.error("Choose a port from 0 to 65535")
        return a
    if a.port is not None or not a.parts or not a.out or Path(a.out).exists():
        p.error("Supply a request and a new --out directory, or use --serve")
    if a.drawings and (
        a.arm != "original"
        or a.view
        or a.sight
        or a.limit is not None
        or a.page is not None
        or a.page_text is not None
    ):
        p.error(
            "Use --drawings with the question alone. It always reads visually using the original model."
        )
    if (a.photo or a.document or a.choose) and not (a.page or a.page_text):
        p.error("Supply a source with --page or --page-text")
    if a.document and (a.limit not in (None, 64) or a.sight):
        p.error("Document mode needs a readable question and 64 decisions")
    if a.limit is not None and not 1 <= a.limit <= 512:
        p.error("Use 1 to 512 decisions")
    if a.phrase and not a.photo:
        p.error("--phrase applies to --photo")
    if a.view in APPROVED and (a.arm != "original" or not a.document):
        p.error("A fitted view needs the original document reader")
    if a.choose:
        if a.view or a.sight or a.limit is not None:
            p.error("The selection method specifies how to present all choices")
        if len(a.alternatives or ()) != 4:
            p.error("Supply exactly four alternatives via --option or --option-file")
    elif a.alternatives:
        p.error("Use --choose when supplying alternatives")
    if a.photo and a.view:
        p.error("Scene reading has a fixed projection")
    return a


def invoke(reader, a):
    parts = [file_input(flag, value) for flag, value in a.parts]
    page = file_input("--page", a.page) if a.page else a.page_text
    if a.drawings:
        with reader.books() as shelf:
            return shelf.ask(*parts)
    if a.choose:
        options = [
            value if flag == "--option" else file_input("--page", value)
            for flag, value in a.alternatives
        ]
        return reader.choose(*parts, page=page, options=options, method=a.choose)
    if a.photo:
        return reader.photograph(
            *parts,
            page=page,
            sight=a.sight,
            phrase=a.phrase,
            limit=a.limit if a.limit is not None else 32,
        )
    return reader.read(
        *parts,
        page=page,
        document=a.document,
        sight=a.sight,
        mode=a.view or "whole",
        limit=a.limit,
    )


@contextmanager
def browser(reader, a):
    port = 8198 if a.port is None else a.port
    if a.drawings:
        from .catalogue_room import Room

        with reader.books() as edition, Room(reader, edition, port) as desk:
            yield desk
    else:
        from .sightline_room import Room

        with Room(reader, port) as desk:
            yield desk


def main(argv=None):
    a = arguments(argv)
    if a.drawings:
        try:
            illustrated_edition()
        except FileNotFoundError as error:
            raise SystemExit(str(error)) from None
    start = perf_counter()
    with opened(a.device, a.folder, arm=a.arm) as reader:
        if a.serve:
            with browser(reader, a) as room:
                print(f"http://127.0.0.1:{room.server_port}/", flush=True)
                try:
                    room.serve_forever()
                except KeyboardInterrupt:
                    pass
            return
        ready = perf_counter()
        answer = invoke(reader, a)
        done = perf_counter()
        meta = answer.save(a.out)
        keys = (
            ("status", "stop", "title", "direction", "source")
            if a.drawings
            else (
                ("task", "method", "index", "option_text")
                if a.choose
                else ("text", "complete", "stop", "path", "mode")
            )
        )
        print(
            json.dumps(
                {k: meta[k] for k in keys}
                | dict(
                    model=reader.about,
                    prepare_s=ready - start,
                    read_s=done - ready,
                    glyphs=None
                    if a.drawings and answer.glyphs is None
                    else str(Path(a.out) / "answer.eqg"),
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
