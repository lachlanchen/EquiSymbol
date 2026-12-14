"""Quote original ink from a long page. Supply text, token files, photos or saved glyphs.

Input flags are repeatable. --source-file reads a UTF-8 document. --source-image
uses the automatic camera and --source-glyph keeps one arbitrary picture intact.
Select one contiguous answer within a folio, up to 16,368 source glyphs.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import torch

from .glyph_input import GlyphInput, Part, digest
from .stream_horizon_reader import Horizon
from .stream_folio import Folio
from .quote_visual_page import Selection
from .stream_token_marks import Message
from types import SimpleNamespace
from .stream_scroll_input import assemble
from .stream_token_marks import build


def export(layer, visual, packet):
    """Split only the transport, after a single attention pass and address decision."""
    spans = []
    first = pixel_count = 0
    for i, g in enumerate(visual.cells):
        pixels = g.width * g.height
        if i > first and (i - first >= 1024 or pixel_count + pixels > 8_000_000):
            spans.append((first, i))
            first = i
            pixel_count = 0
        pixel_count += pixels
    spans.append((first, len(visual)))
    files = {}
    segments = []
    for i, (left, right) in enumerate(spans):
        prefix = "answer" if len(spans) == 1 else f"answer-{i:04}"
        part = Folio(visual.cells[left:right])
        rendered = layer.export(layer.inspect(part), packet=packet)
        files.update({prefix + k[5:]: v for k, v in rendered.items()})
        segments.append(dict(begin=left, end=right, prefix=prefix, visual=part.fingerprint))
    return files, segments


def run(opts):
    dest = opts.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new directory")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    stamp = perf_counter()
    net = Horizon.load(opts.fit, device=opts.device, compiled=False if opts.portable else None)
    ready = perf_counter()
    layer = GlyphInput(release=opts.camera, device=opts.device)
    q = build(layer, opts.question)
    page = assemble(layer, opts.source)
    prepared = perf_counter()
    visual = Folio(page.cells)
    ans = net.predict(q.visual, visual, exhaust=opts.mode == "exhaustive")
    selected = perf_counter()
    transfer = Message(SimpleNamespace(visual=visual, index=page.index), page.readings)
    pointer = SimpleNamespace(start=ans.span.start, stop=ans.span.stop, pictures=ans.visual)
    links = Selection.addresses(pointer, transfer)
    for link in links:
        field = page.index[link["part"]]
        if "pieces" in field:
            link["pieces"] = field["pieces"][link["cell"]]
    files, segments = export(layer, ans.visual, opts.packet)
    files["answer.span"] = ans.packet
    item = dict(
        task="forced-extraction",
        mode=opts.mode,
        fit=opts.fit,
        parameters=net.reader.layer.dimensions(),
        begin=ans.span.start,
        end=ans.span.stop,
        stop="edge",
        question=q.visual.fingerprint,
        source=page.fingerprint,
        visual=ans.visual.fingerprint,
        search=asdict(ans.search),
        segments=segments,
        source_cells=len(page.cells),
        addresses=links,
        source_parts=page.index,
        question_parts=q.index,
        reading=None if opts.pictures_only else transfer.interpret(pointer, partner=opts.qwen_output),
        files={k: digest(v) for k, v in files.items()},
        code=net.reader.sensor.digest,
        seconds=dict(
            restore=ready - stamp,
            prepare=prepared - ready,
            select=selected - prepared,
            return_ink=perf_counter() - selected,
        ),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "result"
        out.mkdir()
        for k, v in files.items():
            (out / k).write_bytes(v)
        (out / "selection.json").write_text(
            json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        out.rename(dest)
    return {
        k: item[k]
        for k in ("task", "mode", "source_cells", "begin", "end", "visual", "reading", "seconds")
    }


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("question", "source"):
        for suffix in ("", "-tokens", "-bytes", "-qwen", "-image", "-glyph", "-frame", "-stream"):
            p.add_argument(
                "--" + name + suffix, action=Part, dest=name, metavar="PATH" if suffix else "TEXT"
            )
    p.add_argument("--source-file", action=Part, dest="source", metavar="PATH")
    p.add_argument("--fit", required=True, help="SHA-256 of the terminal conditional fit receipt")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--mode", choices=("certified", "exhaustive"), default="certified")
    p.add_argument("--camera")
    p.add_argument("--portable", action="store_true")
    p.add_argument("--pictures-only", action="store_true")
    p.add_argument("--qwen-output", action="store_true")
    p.add_argument("--packet", action="store_true")
    p.add_argument("--output", required=True, type=Path)
    return p, p.parse_args(argv)


def main():
    p, opts = arguments()
    try:
        print(json.dumps(run(opts), ensure_ascii=False, allow_nan=False))
    except (ValueError, OSError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
