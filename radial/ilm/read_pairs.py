"""Return the original reply and companion strips, with independent address receipts."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import torch
from radial.glyph_input import Part
from radial.stream_folio import Folio
from radial.stream_ink_sheet import unpack
from .paired import Reader
from .records import Media
from .train_pairs import CAMERAS, camera


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("question", "source"):
        for suffix in (
            "",
            "-image",
            "-frame",
            "-stream",
            "-file",
            "-glyph",
            "-bytes",
            "-tokens",
            "-qwen",
        ):
            p.add_argument(
                "--" + name + suffix, action=Part, dest=name, metavar="PATH" if suffix else "TEXT"
            )
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", type=Path, help="A paired reader in safetensors format")
    model.add_argument("--status", type=Path, help="Terminal status.json from train_pairs")
    p.add_argument("--sha256", required=True, help="Digest of the file supplied via --model or --status")
    p.add_argument("--camera", choices=CAMERAS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    switch = p.add_mutually_exclusive_group()
    switch.add_argument("--together", action="store_true")
    switch.add_argument("--independent", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    return p


def restore(opts):
    pin = opts.sha256
    path = opts.model
    name = opts.camera
    join = True
    if opts.status:
        with opts.status.open("rb") as f:
            raw = f.read(1 << 20)
        if len(raw) >= 1 << 20 or sha256(raw).hexdigest() != pin:
            raise ValueError("Check the course digest")
        s = json.loads(raw)
        if s["complete"] is not True or s["config"]["steps"] != s["step"]:
            raise ValueError("Require a completed model")
        path = opts.status.parent / "reader.safetensors"
        name = name or s["config"]["camera"]
        join = s["config"]["together"]
        pin = s["weights"]
    name = name or "phase"
    use = False if opts.independent else True if opts.together else join
    return Reader.load(path, pin, device=opts.device, layer=camera(name)), pin, name, use


def export(p, reply):
    rec = dict(
        source=reply.source,
        question=reply.request,
        log_probability=reply.log_probability,
        multiplier=reply.multiplier,
    )
    files = {}
    for tag, hit in (("answer", reply.first), ("companion", reply.second)):
        if not hit.verify(p):
            raise ArithmeticError("Corrupt address")
        r = rec[tag] = dict(
            position=hit.position, refusal=hit.absent_probability, marginal=hit.probability
        )
        if hit.answer is None:
            r["status"] = "refused"
            continue
        value = hit.answer
        png = value.png()
        html = value.sheet()
        if not (Folio.read(png) == unpack(html) == value.visual):
            raise ArithmeticError("Pixels changed in transit")
        files.update({tag + ".png": png, tag + ".html": html, tag + ".bin": value.copy.packet})
        r.update(
            status="returned",
            visual=value.visual.fingerprint,
            locations=value.origin,
            projection=value.projection.text,
            unread=value.projection.holes,
        )
    rec["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    return rec, files


def run(opts):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dest = opts.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new output directory")
    start = perf_counter()
    net, pin, view, join = restore(opts)
    restored = perf_counter()
    qt = Media(net.keys).command(opts.question)
    field = net.page(Media(net.layer).command(opts.source))
    seen = perf_counter()
    answer = field.ask(qt, together=join)
    replied = perf_counter()
    rec, files = export(field.tape, answer)
    rec.update(
        model=pin,
        camera=view,
        together=join,
        field_cells=len(field.tape),
        question_cells=len(qt),
        seconds=dict(
            restore=restored - start,
            prepare=seen - restored,
            read=replied - seen,
            encode=perf_counter() - replied,
        ),
    )
    message = json.dumps(rec, ensure_ascii=False, allow_nan=False, indent=2)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as suite:
        stage = Path(suite) / "reply"
        stage.mkdir()
        for k, d in files.items():
            (stage / k).write_bytes(d)
        (stage / "reply.json").write_text(message + "\n")
        stage.rename(dest)
    print(message)
    return rec


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
