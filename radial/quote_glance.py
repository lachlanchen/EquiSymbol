"""Select original glyphs on a supplied page. Every supported question receives one span.

Use --question and --source for text. Append -tokens for native integer JSON,
-qwen for local Qwen3-VL content IDs, -bytes for base64 byte-piece JSON, -image for an unsegmented page, -glyph
for one intact shape, -frame for a framed raster or -stream for EQG/HTML.
Repeat parts to mix them. Source readings are optional and checked after selection.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import torch

from .glyph_input import GlyphInput, Part, digest
from .stream_glance_reader import ARMS, Reader
from .stream_token_marks import build


def run(opts):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dest = opts.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh output directory")
    stamp = perf_counter()
    model = Reader.load(
        opts.arm, opts.fit, device=opts.device, compiled=False if opts.portable else None
    )
    loaded = perf_counter()
    layer = GlyphInput(release=opts.camera, device=opts.device)
    q = build(layer, opts.question)
    s = build(layer, opts.source)
    prepared = perf_counter()
    answer = model.select(q.visual, s.visual)
    selected = perf_counter()
    # Write and verify the entire pictured reply, even if no name can be attached.
    rendered = layer.export(layer.inspect(answer.pictures), packet=opts.packet)
    files = {"answer" + k[5:]: v for k, v in rendered.items()}
    files["answer.edge"] = answer.coordinate
    addresses = answer.addresses(s)
    for addr in addresses:
        part = s.index[addr["part"]]
        if "pieces" in part:
            addr["pieces"] = part["pieces"][addr["cell"]]
    details = dict(
        mode="forced-extraction",
        arm=opts.arm,
        fit=opts.fit,
        parameters=model.layer.dimensions(),
        begin=answer.start,
        end=answer.stop,
        stop="edge",
        probability=answer.probability,
        runner_up=answer.alternative,
        question=q.visual.fingerprint,
        source=s.visual.fingerprint,
        visual=answer.pictures.fingerprint,
        files={k: digest(v) for k, v in files.items()},
        source_parts=s.index,
        question_parts=q.index,
        addresses=addresses,
        reading=None if opts.pictures_only else s.interpret(answer, partner=opts.qwen_output),
        code=model.sensor.digest,
        seconds=dict(restore=loaded - stamp, prepare=prepared - loaded, select=selected - prepared),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "result"
        out.mkdir()
        for filename, data in files.items():
            (out / filename).write_bytes(data)
        (out / "selection.json").write_text(
            json.dumps(details, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        out.rename(dest)
    return {k: details[k] for k in ("mode", "arm", "begin", "end", "visual", "reading", "seconds")}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("question", "source"):
        for kind in ("", "-tokens", "-qwen", "-bytes", "-image", "-glyph", "-frame", "-stream"):
            p.add_argument("--" + key + kind, action=Part, dest=key, metavar="PATH" if kind else "TEXT")
    p.add_argument("--fit", required=True, help="Digest of the terminal find-ARM.json")
    p.add_argument("--arm", choices=ARMS, default="shift")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--qwen-output",
        action="store_true",
        help="Also emit Qwen content IDs when backed by source text",
    )
    p.add_argument("--packet", action="store_true", help="Also write the visual answer in EQG format")
    p.add_argument(
        "--portable",
        action="store_true",
        help="Use the reference implementation without C++ compilation",
    )
    p.add_argument(
        "--pictures-only", action="store_true", help="Do not project returned glyphs back to source text"
    )
    p.add_argument("--camera", help="Optional image segmentation receipt")
    p.add_argument("--output", type=Path, required=True)
    return p, p.parse_args(argv)


def main():
    p, opts = arguments()
    try:
        info = run(opts)
    except (ValueError, OSError) as e:
        p.error(str(e))
    print(json.dumps(info, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
