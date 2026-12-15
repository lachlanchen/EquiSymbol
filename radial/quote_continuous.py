"""Read a long page on one CPU core with the bundled visual network. Supply text, token files, photos or saved glyphs.

Input flags are repeatable. --source-file reads a UTF-8 document. --source-image
uses the automatic camera and --source-glyph keeps one arbitrary picture intact.
For selection from a page, every result is a forced span (up to 96 cells).
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2

from .glyph_input import Part, digest
from .page_photograph import PageInput
from .paired_ink import WEIGHTS
from .stream_glance_cpu import PARAMETERS
from .stream_scroll import WINDOWS
from .continuous_page import Reader
from .stream_scroll_input import assemble
from .stream_token_marks import build


def run(opts):
    dest = opts.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new directory")
    cv2.setNumThreads(1)
    stamp = perf_counter()
    net = Reader.load(opts.weights)
    ready = perf_counter()
    layer = PageInput()
    q = build(layer, opts.question)
    page = assemble(layer, opts.source)
    prepared = perf_counter()
    outcomes, diag = net.predict(q.visual, page.cells, (opts.mode,))
    selected = perf_counter()
    ans = outcomes[opts.mode]
    links = page.locate(ans)
    rendered = layer.export(layer.inspect(ans.visual), packet=opts.packet)
    files = {"answer" + k[5:]: v for k, v in rendered.items()}
    files["answer.scroll"] = ans.packet
    item = dict(
        task="forced-extraction",
        mode=opts.mode,
        weights=opts.weights,
        packed_sha256=WEIGHTS[opts.weights],
        parameters=PARAMETERS,
        begin=ans.left,
        end=ans.right,
        stop="edge",
        question=q.visual.fingerprint,
        source=page.fingerprint,
        visual=ans.visual.fingerprint,
        score=ans.score,
        windows=None if diag is None else asdict(diag),
        source_cells=len(page.cells),
        addresses=links,
        source_parts=page.index,
        question_parts=q.index,
        reading=None if opts.pictures_only else page.interpret(ans, partner=opts.qwen_output),
        files={k: digest(v) for k, v in files.items()},
        camera_learned_parameters=0,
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
    p.add_argument("--weights", choices=tuple(WEIGHTS), default="together")
    p.add_argument("--mode", choices=WINDOWS, default="aligned")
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
