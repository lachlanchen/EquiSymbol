"""Read five printed receipt fields. Preserve each selected occurrence and its spelling."""

from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys

import cv2
import torch

from radial.stream_folio import png
from .visual_dialogue import ink, exchange, reading, runtime, receipts


def export(page, form, model, out):
    assets = dict(form.packets)
    for field in form.fields:
        for key in ("answer", "witness"):
            path = field[key]
            if not path:
                continue
            restored = reading.opaque(assets[path])
            if key == "witness":
                raw = restored.cells[0].original().convert("RGB")
                crop = page.crop(form.boxes[field["site"] - 1])
                if (
                    len(restored) != 1
                    or raw.size != crop.size
                    or raw.tobytes() != crop.tobytes()
                ):
                    raise ValueError(
                        "Selected mark differs from the photographed occurrence"
                    )
                display = png(raw)
            else:
                display = exchange.preview(restored)
            assets[Path(path).with_suffix(".png").name] = display
    result = form.as_dict()
    result.update(
        condition=model.condition,
        weights=model.pins,
        parameters=model.parameters,
        rgb=ink.visual_hash(page),
        size=list(page.size),
        files={k: sha256(v).hexdigest() for k, v in assets.items()},
    )
    exchange.save(out, result, assets)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--folder", type=Path, default=receipts.DEFAULT)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="cpu")
    p.add_argument("--condition", choices=receipts.CONDITIONS, default="joint")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.out.exists():
        p.error("Choose a new output folder")
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    page = ink.photo(exchange.read("image", args.receipt))
    with redirect_stdout(sys.stderr), runtime.machine(args.device) as device:
        model = receipts.Reader.load(
            args.folder, device=device, condition=args.condition
        )
        form = model.page(page)
        export(page, form, model, args.out)
    print(json.dumps(form.fields, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
