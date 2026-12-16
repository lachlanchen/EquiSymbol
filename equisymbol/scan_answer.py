"""Answer a question about a whole scan, a printed message, tokens or glyphs.

The manifest identifies a locally trained scan reader. Both saved streams may
be opened directly or used as input to the model. No OCR software is required.
"""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch

from radial.stream_folio import png
from radial.stream_ink_sheet import sheet, unpack
from .scan import ScanReader
from .stream import decode
from .vision import save


def pack(answer, *, picture_only=False):
    """Keep the sampled geometry and the transmitted answer distinct."""
    files = {}
    meta = {k: v for k, v in answer.items() if k not in ("visual", "original", "codes")}
    if answer["status"] == "ok":
        for key in ("original", "visual"):
            marks = answer[key]
            payload = sheet(marks)
            if unpack(payload).fingerprint != marks.fingerprint:
                raise ValueError("Output pixels were altered")
            files[key + ".html"] = payload
            files[key + ".png"] = png(marks.canvas(columns=min(96, len(marks)), side=48))
        if not picture_only:
            bits = answer["codes"].detach().cpu().numpy() > 0
            files["walsh.bin"] = np.packbits(bits, axis=1, bitorder="big").tobytes()
            meta.update(code="128 signs per glyph, positive bit set, most significant first")
    if picture_only:
        meta.pop("text")
    return meta, files


def read(model, kind, value):
    if kind == "image":
        return model.scan(Path(value).read_bytes())
    return model.prepare(decode(kind, value))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checksum", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pictures-only", action="store_true")
    for field in ("source", "question"):
        group = p.add_mutually_exclusive_group(required=True)
        for kind in ("text", "image", "tokens", "ink", "mark"):
            group.add_argument(
                "--" + field + ("" if kind == "text" else "-" + kind), dest=field + "_" + kind
            )
        p.add_argument(
            "--edit-" + field,
            action="append",
            metavar="INDEX=PICTURE",
            help="Replace one mark with a picture",
        )
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    model = ScanReader.load(args.manifest, args.checksum, device=args.device)

    def value(field):
        chosen = next(
            (k, getattr(args, field + "_" + k))
            for k in ("text", "image", "tokens", "ink", "mark")
            if getattr(args, field + "_" + k) is not None
        )
        s = read(model, *chosen)
        for replace in getattr(args, "edit_" + field) or ():
            j, sep, path = replace.partition("=")
            if not sep:
                raise ValueError("Supply zero-based offset and image path")
            s = s.change(int(j), decode("mark", path))
        return s

    reply = model.ask(value("question"), value("source"))
    meta, files = pack(reply, picture_only=args.pictures_only)
    meta.update(model=args.checksum, files={k: sha256(v).hexdigest() for k, v in files.items()})
    save(args.output, meta, files)
    print(json.dumps(meta, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
