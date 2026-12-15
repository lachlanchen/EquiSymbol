"""Visual language at the glyph boundary. Repeat input switches to concatenate in order.

'read' selects a span in the source. 'write' draws and copies freely and needs
the separate writer checkpoint. --source-image segments a page automatically.
--source-glyph supplies one unsegmented picture. --source-frame reads an
exact framed PNG. --source-stream reads a previously returned HTML sheet.
--source-tokens and --source-qwen take a JSON array of content token IDs.
--source-bytes takes an array of base64 UTF-8 pieces. --source-file reads
UTF-8. The same options are available for the question.
"""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .language import Model, Tape, Input
from ..glyph_input import Part
from ..stream_scroll_input import assemble
from ..stream_scroll import WINDOWS
from ..stream_folio import Folio
from ..stream_ink_sheet import unpack


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("task", choices=("read", "write"))
    for name in ("question", "source"):
        for suffix in (
            "",
            "-tokens",
            "-bytes",
            "-qwen",
            "-image",
            "-glyph",
            "-frame",
            "-file",
            "-stream",
        ):
            p.add_argument(
                "--" + name + suffix, action=Part, dest=name, metavar="PATH" if suffix else "TEXT"
            )
    p.add_argument("--press", choices=("shape", "trained"), default="shape")
    p.add_argument("--edition", choices=("together", "more", "original"))
    p.add_argument("--mode", choices=WINDOWS)
    p.add_argument("--weights", type=Path, help="path to an exported student")
    p.add_argument("--sha256", help="digest of the exported weights")
    p.add_argument("--maximum", type=int, help="maximum number of visual actions in write mode")
    p.add_argument(
        "--pictures-only", action="store_true", help="detach text and token coordinates before inference"
    )
    p.add_argument(
        "--qwen-output",
        action="store_true",
        help="include Qwen content IDs where a complete projection is available",
    )
    p.add_argument("--output", required=True, type=Path)
    return p


def run(opts):
    import cv2

    cv2.setNumThreads(1)
    root = opts.output
    if root.exists() or root.is_symlink():
        raise FileExistsError("Choose a new directory")
    if not opts.question or (opts.task == "read" and not opts.source):
        raise ValueError("Need a question and, for reading, a source")
    if opts.pictures_only and opts.qwen_output:
        raise ValueError("Token IDs require a projection")
    if opts.task == "write" and (opts.mode or opts.edition):
        raise ValueError("Only read has a selection mode and edition")
    if opts.task == "read" and opts.maximum is not None:
        raise ValueError("Only write has a maximum action count")
    then = perf_counter()
    if opts.weights or opts.sha256 is not None:
        if opts.task != "read" or opts.edition or not opts.weights or not opts.sha256:
            raise ValueError("For a custom reader supply --weights and --sha256 in place of --edition")
        net = Model.load(opts.weights, opts.sha256, layer=Input(opts.press))
    else:
        net = Model(edition=opts.edition or "together", layer=Input(opts.press))

    def tape(parts):
        if not parts:
            return None
        value = Tape(assemble(net.input, parts))
        return value.blind() if opts.pictures_only else value

    q, s = tape(opts.question), tape(opts.source)
    content = dict(
        question=q.fingerprint,
        source=s.fingerprint if s else None,
        press=opts.press,
        question_length=len(q),
        source_length=len(s) if s else 0,
    )
    ready = perf_counter()
    if opts.task == "read":
        answer = net.read(q, s, mode=opts.mode or "aligned")
        settings = dict(edition=net.edition, mode=opts.mode or "aligned")
    else:
        import torch

        torch.set_num_threads(1)
        settings = dict(
            maximum=128 if opts.maximum is None else opts.maximum, project=not opts.pictures_only
        )
        answer = net.write(q, s, **settings)
    predicted = perf_counter()
    report = dict(
        task=opts.task,
        settings=settings,
        input=content,
        stop=answer.stop,
        cells=len(answer.visual),
        visual=answer.visual.fingerprint,
        score=answer.score,
        origin=answer.origin,
        trace=answer.trace,
        corrections=answer.corrections,
        seconds=dict(prepare=ready - then, load_and_predict=predicted - ready),
    )
    payload = {}
    if answer.copy is not None:
        code = asdict(answer.copy)
        payload["address.bin"] = code.pop("packet")
        report["address"] = code
    if len(answer.visual):
        payload["answer.html"] = answer.sheet()
        payload["answer.png"] = answer.png()
        if (
            unpack(payload["answer.html"]) != answer.visual
            or Folio.read(payload["answer.png"]) != answer.visual
        ):
            raise ArithmeticError("Changed pixels during export")
    if not opts.pictures_only:
        lens = answer.projection
        report["projection"] = dict(
            text=lens.text, cells=lens.cells, holes=lens.holes, native_ids=lens.tokens()
        )
        if opts.qwen_output:
            report["projection"]["qwen_ids"] = lens.tokens("qwen")
    report["files"] = {k: sha256(v).hexdigest() for k, v in payload.items()}
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temporary:
        out = Path(temporary)
        for name, data in payload.items():
            (out / name).write_bytes(data)
        (out / "answer.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
        )
        out.rename(root)
    return report


def main():
    p = parser()
    try:
        report = run(p.parse_args())
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
