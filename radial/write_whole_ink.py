"""Write one whole glyph at a time and optionally read the resulting ink.

Combine text, encoded fragments, single drawings, scans or exported glyph
streams. --read interprets the final answer, --read --unique permits only an
exact unique printed form. Lifted unknowns always stay at their pixel address.
The optional --library uses the published optical head for the lookup only.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import write_glyphs as common, stream_written_page as paper
from .glyph_input import Part
from .stream_whole_ink_desk import Writer, Window, Unique
from .stream_token_marks import build
from .read_glyphs import save
from .write_cursive import Surface, history, project


def run(o):
    if o.output.exists() or o.output.is_symlink():
        raise FileExistsError("Use a new output directory")
    if not o.question or not 1 <= o.limit <= 2048 or not 1 <= o.width <= 4096 or not 0 <= o.minimum <= 1:
        raise ValueError("Check question and limits")
    if o.unique and (not o.read or o.minimum <= 0):
        raise ValueError("Unique spelling requires --read and a positive threshold")
    if o.qwen_output and not o.read:
        raise ValueError("--qwen-output requires --read")
    if o.library and (not o.read or o.prefix or o.source):
        raise ValueError("A visit requires a readable question alone")
    start = perf_counter()
    surface = Surface(o.print_mode, o.device)
    question = build(surface, o.question)
    passage = build(surface, o.source) if o.source else None
    previous, prefix = history(surface, o)
    if len(prefix) + o.limit > 2048:
        raise ValueError("Use a shorter prefix or a lower event limit")
    q = question.visual
    source = passage.visual if passage else None
    joint = surface.symbols if o.illustrated or o.read or o.packet else None
    layout = common.media(q, source, joint, o.illustrated)
    prepared = perf_counter()
    net = Writer.load(o.arm, o.fit, device=o.device)
    window = Window()
    controls = dict(
        maximum=o.limit, width=o.width, cache=not o.no_cache, full=o.all_intervals, sensor=window
    )
    elapsed = 0.0

    def draw(page):
        nonlocal elapsed
        t = perf_counter()
        output = net.write(page, prefix=prefix, **controls)
        elapsed += perf_counter() - t
        return output

    ready = perf_counter()
    answer = draw(layout)
    files = {}
    before = None
    visit = None
    teacher = None
    if o.library:
        visit = dict(status="no_request")
        if answer.lookup:
            teacher = paper.visual.Interpreter.load(net.spec["replay"])
            first, _ = project(answer, teacher, joint, o.minimum, False)
            with closing(common.library(expand=o.library == "room")) as shelf:
                more, given, visit = common.requested(
                    layout, answer, first, q, joint, shelf, illustrate=o.illustrated
                )
            before = common.answer_info(answer)
            save(joint, files, "request", answer.cells, not o.packet)
            if more is not None:
                source = given
                layout = more
                answer = draw(layout)
    # Save the unprojected reply first. Every optional string is a separate hypothesis.
    for name, folio in (
        ("answer", answer.cells),
        ("question", q),
        ("source", source),
        ("prefix", previous.visual if previous else None),
    ):
        if folio is not None:
            save(joint, files, name, folio, not o.packet)
    files["boundaries.json"] = (json.dumps(paper.boundary(answer.parts)) + "\n").encode()
    annotation = None
    if o.read:
        if o.unique:
            decoder = Unique.load(net.spec["atlas"])
        else:
            if teacher is None:
                teacher = paper.visual.Interpreter.load(net.spec["replay"])
            decoder = teacher
        annotation = project(answer, decoder, joint, o.minimum, o.qwen_output)[1]
        annotation["method"] = "unique" if o.unique else "optical"
    row = dict(
        arm=o.arm,
        fit=o.fit,
        weights=net.spec["selected"]["weights"],
        parameters=net.spec["parameters"],
        palette=net.spec["atlas"],
        optical_weights=teacher.weights if teacher is not None else None,
        input=question.index,
        source=passage.index if passage else None,
        layout=layout.roles,
        prefix=previous.index if previous else None,
        prior_events=len(prefix),
        request=before,
        visit=visit,
        **common.answer_info(answer),
        readout=annotation,
        files={k: sha256(b).hexdigest() for k, b in files.items()},
        seconds=dict(
            inputs=prepared - start, load=ready - prepared, writer=elapsed, total=perf_counter() - start
        ),
    )
    files["answer.json"] = (
        json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()
    o.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=o.output.parent) as tmp:
        repo = Path(tmp) / "result"
        repo.mkdir()
        for name, b in files.items():
            (repo / name).write_bytes(b)
        repo.rename(o.output)
    return row


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("question", "source", "prefix"):
        for suffix in ("", "-tokens", "-bytes", "-qwen", "-image", "-glyph", "-frame", "-stream"):
            p.add_argument(
                "--" + name + suffix, action=Part, dest=name, metavar="PATH" if suffix else "TEXT"
            )
    p.set_defaults(arm="whole")
    p.add_argument(
        "--unique", action="store_true", help="Require pixel identity and withhold ambiguous names"
    )
    p.add_argument("--fit", required=True, help="SHA-256 of the selected terminal receipt")
    p.add_argument("--boundaries", type=Path)
    p.add_argument("--packet", action="store_true", help="Save reversible EQG streams")
    p.add_argument("--print-mode", choices=("trained", "shape"), default="trained")
    p.add_argument("--illustrated", action="store_true")
    p.add_argument("--read", action="store_true", help="Interpret pictures after writing")
    p.add_argument(
        "--qwen-output", action="store_true", help="Also export Qwen token IDs for readable runs"
    )
    p.add_argument("--library", choices=("fit", "room"))
    p.add_argument("--minimum", type=float, default=0.8)
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--width", type=int, default=4096)
    p.add_argument("--all-intervals", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args(argv)


def main():
    import torch
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    row = run(parse())
    print(
        json.dumps(
            {k: row[k] for k in ("arm", "end", "lookup", "glyphs", "sha256", "seconds")}, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
