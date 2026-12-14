"""Answer a question with a sequence of original glyphs, keeping any unencoded ink."""

from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from time import perf_counter
import cv2
import torch

from .answer_page import ingest, encode
from .read_lines import h
from .stream_exchange import loads
from .stream_passage_pointer import Reader, OPTICAL
from .stream_quote_page import Page, answer, transport
from .stream_folio import png


def capture(joint, options, prefix, files):
    """Separate spelling estimates from camera images, even on perfectly legible text."""
    view, blobs, details = ingest(joint, **options)
    if details["kind"] == "print":
        original = joint.read(loads(blobs["original.eqg"], joint)).cells
        raw = Page.prepare(original, details["positions"])
        if (
            raw.original.fingerprint != details["original"]
            or len(raw.cells) != len(view)
            or any(details["rectangles"][n]["kind"] != "layout" for n in details["omitted"])
        ):
            raise ValueError("A reading lost an image or shifted the original positions")
    else:
        raw = Page.prepare(view)
    files.update({prefix + "-" + k: b for k, b in blobs.items()})
    encode(joint, raw.cells, files, prefix)
    return raw, details


def generate(reader, question, source, *, compare=False):
    t = perf_counter()
    files = {}
    seen, d = capture(reader.joint, source, "source", files)
    prompt, q = capture(reader.joint, question, "question", files)
    ready = perf_counter()
    choices = answer(reader, prompt, seen, compare=compare)
    solved = perf_counter()
    responses = {}
    for arm, reply in choices.items():
        marks = reply.marks
        record = reply.trace()
        if d["kind"] == "print":
            record["rectangles"] = [d["rectangles"][i] for i in reply.positions]
        stem = "answer" if arm == reader.arm else "suppressed"
        encode(reader.joint, marks.visual, files, stem)
        if transport(reader.joint, seen, marks.edges, record) != files[stem + ".eqg"]:
            raise ArithmeticError("Display and source interval differ")
        files[stem + ".edge"] = marks.edges
        files[stem + ".png"] = png(marks.visual.canvas(columns=min(len(marks.visual), 16), side=64))
        responses[arm] = record
    return files, dict(
        method=reader.arm,
        source=d,
        question=q,
        views=responses,
        selected_pixels=seen.cells.fingerprint,
        question_pixels=prompt.cells.fingerprint,
        files={k: h(v) for k, v in files.items()},
        seconds=dict(ingest=ready - t, select=solved - ready, export=perf_counter() - solved),
        requires_answer_in_passage=True,
    )


def source(opts, group):
    values = {}
    if group == "question":
        values.update(text=opts.question, stream=opts.question_stream, scan=opts.question_scan)
    else:
        values.update(text=opts.text, stream=opts.stream, scan=opts.scan)
    for key in ("scan", "stream"):
        path = values[key]
        if path is not None:
            limit = (24 if key == "scan" else 64) << 20
            if path.stat().st_size > limit:
                raise ValueError("Use a smaller source")
            values[key] = path.read_bytes()
    return dict(**values, method=opts.layout)


def main():
    parser = ArgumentParser(description=__doc__)
    passage = parser.add_mutually_exclusive_group(required=True)
    passage.add_argument("--text")
    passage.add_argument("--stream", type=Path, help="A saved .eqg or image-only HTML page")
    passage.add_argument("--scan", type=Path)
    question = parser.add_mutually_exclusive_group(required=True)
    question.add_argument("--question")
    question.add_argument("--question-stream", type=Path)
    question.add_argument("--question-scan", type=Path)
    parser.add_argument("--model", choices=["image", "native", "partner"], required=True)
    parser.add_argument("--fit", required=True, help="SHA-256 of the matching terminal fit receipt")
    parser.add_argument(
        "--stroke-vote", metavar="SHA", help="Add stroke votes from the qualified encoder"
    )
    parser.add_argument("--layout", choices=["learned", "camera"], default="learned")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--compare", action="store_true", help="Also zero the pre-answer attention channel"
    )
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory")
    opts = parser.parse_args()
    if opts.output.exists() or (opts.compare and opts.model == "image"):
        parser.error("Use a new folder. The image control has no language attention.")
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cv2.setNumThreads(1)
    doc = source(opts, "passage")
    request = source(opts, "question")
    reader = Reader.load(opts.model, opts.fit, device=opts.device)
    votes = None
    if opts.stroke_vote:
        from .stream_script_extension import Sensor

        sensor = Sensor.load(opts.stroke_vote, device=opts.device)
        reader, votes = sensor.attach(reader, opts.fit)
    t = perf_counter()
    files, record = generate(reader, request, doc, compare=opts.compare)
    if votes is not None:
        guess = record["views"][reader.arm]["estimates"]
        record["stroke_vote"] = sensor.receipt | votes.report(
            guess["question"], guess["page"], record["source"].get("positions")
        )
    record.update(fit=opts.fit, reading_layer=OPTICAL, device=opts.device)
    record["seconds"]["restore_and_inputs"] = t - start
    opts.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=opts.output.parent) as folder:
        path = Path(folder)
        for file, value in files.items():
            (path / file).write_bytes(value)
        (path / "answer.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        if opts.output.exists():
            raise FileExistsError(opts.output)
        path.rename(opts.output)
    chosen = record["views"][reader.arm]
    print(
        json.dumps(
            dict(
                source_positions=chosen["original_positions"],
                reading_estimate=chosen["estimates"]["answer"],
                unencoded=chosen["anonymous"],
                model=reader.arm,
                output=str(opts.output),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
