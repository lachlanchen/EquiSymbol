"""Write a stream of pictures with the tied or separate small model.

Repeat --question and --source flags to interleave writing and drawings.
--question-image automatically divides a scan. --question-glyph keeps a
picture as one mark. --prefix-stream plus --boundaries continues an edited
reply. An answer is always returned as original images when nonempty.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import write_glyphs as common, stream_written_page as paper
from .glyph_input import GlyphInput, Part
from .stream_cursive_desk import Writer, Window, ARMS
from .stream_token_marks import build, vocabulary, partner_bytes
from .stream_selection_base import lexicon
from .read_glyphs import save


class Surface(GlyphInput):
    """Use the training print for typed scalars, or shape a run on request.

    Importing a framed image never invokes an alphabet, tokenizer or OCR.
    """

    def __init__(self, print_mode, device="cpu"):
        super().__init__(device=device)
        self.print_mode = print_mode

    @cached_property
    def symbols(self):
        return lexicon()[1]

    @cached_property
    def segmenter(self):
        from .stream_auto_input import load

        return load(device=self.device)

    def part(self, value):
        if isinstance(value, str) and self.print_mode == "trained":
            if not 0 < len(value) <= 4096:
                raise ValueError("Use 1 to 4096 scalars")
            page = self.symbols.alphabet.spelling.render(value.encode()).strip_labels()
            if len(page) != len(value):
                raise ValueError("Unaligned scalar images")
            return page, dict(kind="text", offsets=tuple(range(len(value) + 1)))
        if isinstance(value, bytes):
            return self.segmenter.part(value)
        return super().part(value)


def project(reply, net, joint, minimum, partner):
    """Keep holes for new drawings and name only after a complete visual action."""
    read = paper.interpret(reply, net, known=joint.known)
    parts = []
    text = []

    def submit():
        if not text:
            return
        word = "".join(text)
        native = vocabulary().encode(word)
        if vocabulary().decode(native) != word:
            raise ArithmeticError("Lost spelling")
        unit = dict(text=word, native=native)
        if partner:
            other = partner_bytes()
            ids = other.encode(word)
            if b"".join(other.words[k] for k in ids) != word.encode():
                raise ArithmeticError("Partner byte drift")
            unit["qwen"] = ids
        parts.append(unit)
        text.clear()

    for i, (char, prob) in enumerate(zip(read.names, read.probabilities, strict=True)):
        if char is not None and (prob is None or prob >= minimum):
            text.append(char)
        else:
            submit()
            parts.append(dict(cell=i))
    submit()
    whole = "".join(v["text"] for v in parts) if all("text" in v for v in parts) else None
    return read, dict(predictions=asdict(read), minimum=minimum, parts=parts, text=whole)


def history(surface, o):
    if not o.prefix:
        if o.boundaries:
            raise ValueError("Boundaries need an image stream")
        return None, ()
    before = build(surface, o.prefix)
    record = json.loads(common.read(o.boundaries, 1 << 20)) if o.boundaries else None
    return before, paper.reenter(before.visual, record)


def run(o):
    if o.output.exists() or o.output.is_symlink():
        raise FileExistsError("Use a new output directory")
    if not o.question or not 1 <= o.limit <= 2048 or not 1 <= o.width <= 4096 or not 0 <= o.minimum <= 1:
        raise ValueError("Check question and limits")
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
    if o.library:
        visit = dict(status="no_request")
        if answer.lookup:
            first, _ = project(answer, net, joint, o.minimum, False)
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
    annotation = project(answer, net, joint, o.minimum, o.qwen_output)[1] if o.read else None
    row = dict(
        arm=o.arm,
        fit=o.fit,
        weights=net.spec["selected"]["weights"],
        parameters=net.spec["parameters"],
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
    p.add_argument("--arm", choices=ARMS, default="tied")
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
