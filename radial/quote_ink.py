"""Select an original sequence of pictures from type, a scan, or a sequence of marks."""

from __future__ import annotations
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from time import perf_counter
import cv2
import torch

from .stream_interval_asset import load, predict, Page
from .stream_ink_sheet import sheet, unpack
from .stream_folio import png
from .stream_unlabelled_raster import from_images


def input_page(options, name, files, joint):
    raw = getattr(options, name + "_frames")
    if raw:
        if len(raw) > 256 or sum(p.stat().st_size for p in raw) > 64 << 20:
            raise ValueError("Use fewer or smaller frame sheets")
        return Page.prepare(from_images([p.read_bytes() for p in raw])), dict(kind="frames")
    from .quote_page import capture, source

    return capture(joint, source(options, name), name, files)


@torch.inference_mode()
def generate(reader, opts):
    """Frame sheets in both positions bypass all text and document resources."""
    t = perf_counter()
    joint = None
    if not (opts.question_frames and opts.source_frames):
        from .stream_selection_base import lexicon

        _, joint = lexicon()
    files = {}
    q, qs = input_page(opts, "question", files, joint)
    p, ps = input_page(opts, "source", files, joint)
    a = perf_counter()
    mark, trace = predict(reader, q, p)
    b = perf_counter()
    ans = mark.visual
    files["answer.edge"] = mark.edges
    files["answer.png"] = png(ans.canvas(columns=min(len(ans), 16), side=64))
    files["answer.html"] = sheet(ans)
    if unpack(files["answer.html"]).strip_labels() != ans:
        raise ArithmeticError("Changed answer image")
    if joint is not None:
        from .answer_page import encode

        encode(joint, ans, files, "answer")
    for name, cells in [("source", p.cells), ("question", q.cells), ("answer", ans)]:
        rasters = list(cells.pages())
        if from_images(rasters) != cells.strip_labels():
            raise ArithmeticError("Changed frame sheet")
        for k, raster in enumerate(rasters):
            files[f"{name}-{k:03}.png"] = raster
    trace.update(
        inputs=dict(question=qs, source=ps),
        seconds=dict(ingest=a - t, selection=b - a, export=perf_counter() - b),
        frames_only=joint is None,
        files={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    return files, trace


def main():
    parser = ArgumentParser(description=__doc__)
    p = parser.add_mutually_exclusive_group(required=True)
    p.add_argument("--text")
    p.add_argument("--stream", type=Path)
    p.add_argument("--scan", type=Path)
    p.add_argument(
        "--source-frames",
        nargs="+",
        type=Path,
        metavar="PNG",
        help="Original framed glyph sheets in order",
    )
    q = parser.add_mutually_exclusive_group(required=True)
    q.add_argument("--question")
    q.add_argument("--question-scan", type=Path)
    q.add_argument("--question-stream", type=Path)
    q.add_argument("--question-frames", type=Path, nargs="+", metavar="PNG")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--layout", choices=("learned", "camera"), default="learned")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    opts = parser.parse_args()
    if opts.output.exists():
        parser.error("Use a new output directory")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    t = perf_counter()
    reader = load(device=opts.device)
    boot = perf_counter() - t
    outputs, result = generate(reader, opts)
    result["seconds"]["restore"] = boot
    result["device"] = opts.device
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=opts.output.parent) as tmp:
        for name, blob in outputs.items():
            (Path(tmp) / name).write_bytes(blob)
        (Path(tmp) / "answer.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
        )
        if opts.output.exists():
            raise FileExistsError(opts.output)
        Path(tmp).rename(opts.output)
    print(
        json.dumps(
            {k: result[k] for k in ("original_positions", "score", "stop", "sha256")}, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
