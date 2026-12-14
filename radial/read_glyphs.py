"""Read and answer through an ordered sequence of original glyphs.

The printed view remains available independently of the proposed spelling.
A selector returns an actual interval on that view. An assistant writes a new
reply. Neither output depends on display text being available.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import cv2
import torch
from .stream_folio import Folio, png
from .stream_open_print import OpenPrint, WEIGHTS, VOTES, Surface
from .stream_selection_base import lexicon
from .stream_exchange import loads
from .stream_ink_sheet import sheet, unpack
from .read_lines import h


@dataclass(frozen=True)
class Input:
    original: Folio
    visible: Surface
    details: dict


def direct(joint, *, text=None, stream=None, frames=None, outlines=None):
    if sum(x is not None for x in (text, stream, frames)) != 1:
        raise ValueError("Supply text, a stream or framed images")
    if text is not None:
        if not isinstance(text, str) or not 1 <= len(text) <= 4096:
            raise ValueError("Use 1 to 4,096 characters")
        page = joint.alphabet.spelling.render(text.encode())
        info = dict(kind="text", source=h(text.encode()))
        page = outlines.display(joint, page) if outlines else page
    elif stream is not None:
        if len(stream) > 64 << 20:
            raise ValueError("Choose a smaller stream")
        page = unpack(stream) if stream.startswith(b"<") else joint.read(loads(stream, joint)).cells
        info = dict(kind="stream", source=h(stream))
    else:
        if not 1 <= len(frames) <= 256 or sum(map(len, frames)) > 64 << 20:
            raise ValueError("Too many frame bytes")
        page = Folio.join(frames)
        info = dict(kind="frames", sources=[h(frame) for frame in frames])
    if not 1 <= len(page) <= 4096:
        raise ValueError("Need one to 4,096 cells")
    page = page.strip_labels()
    presented = outlines.project(joint, page).reading if outlines else page
    letters = tuple(map(joint.known, presented.cells))
    if text is not None and letters != tuple(text):
        raise ValueError("Unable to recover the typed spelling")
    visible = Surface(page, letters, tuple(range(len(page))), (None,) * len(page), (None,) * len(page))
    return Input(page, visible, info)


def observe(engine, image, confidence=0.0):
    data = engine.observe(image)
    proposed = engine.regions is not None
    view = data.view(confidence=confidence, regions=proposed)
    if not 1 <= len(view.visual) <= 4096:
        raise ValueError("Use a shorter page")
    return Input(
        data.capture.folio,
        view,
        dict(
            kind="scan",
            source=h(image),
            reader=WEIGHTS,
            region_model=VOTES if proposed else None,
            threshold=confidence,
            turns=int(data.capture.view.orientation.turns),
            deskew=float(data.capture.view.deskew),
            original_plane=data.photo.size,
            deskewed_plane=data.capture.plane.size,
            cuts=[dict(box=g.box, kind=g.method, line=g.line) for g in data.capture.folio.cells],
        ),
    )


def outlines():
    from .stream_visible import Impressions, INDEX, PIN

    return Impressions.load(INDEX, PIN)


def save(joint, files, name, glyphs, pictures):
    """Allow a strict image-only result. Verify every representation we offer."""
    if not len(glyphs):
        return
    if pictures:
        b = sheet(glyphs)
        if unpack(b).strip_labels() != glyphs.strip_labels():
            raise ArithmeticError("Incomplete visible record")
        files[name + ".html"] = b
    else:
        from .answer_page import encode

        encode(joint, glyphs, files, name)
    if name == "answer":
        for i, frame in enumerate(glyphs.pages(columns=16)):
            files[f"answer-{i:03}.png"] = frame
        if (
            Folio.join(
                [v for n, v in files.items() if n.startswith("answer-") and n.endswith(".png")]
            ).strip_labels()
            != glyphs.strip_labels()
        ):
            raise ArithmeticError("The raw answer changed")
        if len(glyphs) <= 512:
            files["answer.png"] = png(glyphs.canvas(columns=min(16, len(glyphs)), side=64))


def describe(joint, entry, name, files, pictures=False):
    v = entry.visible
    save(joint, files, name, entry.original, pictures)
    save(joint, files, name + "-visible", v.visual, pictures)
    d = dict(
        **entry.details,
        original=entry.original.fingerprint,
        visible=v.visual.fingerprint,
        cells=len(v.visual),
        origins=v.origins,
        boxes=v.boxes,
    )
    if not pictures:
        view = v.named(joint)
        save(joint, files, name + "-reading", view, False)
        d.update(reading=view.fingerprint, projection=v.record())
    return d


def select(joint, source, question, backend, device):
    from .stream_quote_page import Page

    prompt = Page.prepare(question.visible.visual)
    passage = Page.prepare(source.visible.visual)
    if backend == "glyphs":
        from . import stream_interval_asset

        model = stream_interval_asset.load(device=device)
        mark, result = stream_interval_asset.predict(model, prompt, passage)
    elif backend == "complete":
        from .stream_passage_pointer import Reader
        from .stream_quote_evidence import FIT, read

        model = Reader.load("native", FIT, device=device)
        reply, likelihood = read(model, prompt, passage)
        mark = reply.marks
        result = dict(**reply.trace(), evidence=likelihood, stop="edge", requires_answer_in_passage=True)
    else:
        raise ValueError("Use a visual or full native quotation")
    ink, idx = passage.locate(mark.edges)
    if ink.strip_labels() != mark.visual.strip_labels():
        raise ArithmeticError("Quotation lost original ink")
    result["visible_positions"] = idx
    result["camera_positions"] = [source.visible.origins[k] for k in idx]
    result["source_boxes"] = [source.visible.boxes[k] for k in idx]
    result["selected"] = mark.visual.fingerprint
    return mark.visual, mark.edges, result


def speak(joint, codec, source, question, task, engine, device, limit):
    from .stream_reading_desk import prompt_page

    view = source.visible.named(joint)
    prompt = question.visible.named(joint) if question else None
    marks = []

    def notify(index, decision):
        if len(marks) != index:
            raise ArithmeticError("Disordered strokes")
        marks.append(
            dict(surface=decision.surface.fingerprint, size=len(decision.surface), end=decision.boundary)
        )

    controls = {}
    if engine == "partner":
        from .stream_language_view import framed
        from .stream_page_language import PageLanguage

        model = PageLanguage.load(joint.alphabet.spelling.tiles, device=device)
        request = framed(joint, view, prompt, task)
        reply = model.generate(request.prepare(model), limit=limit, show=notify)
        controls["planes"] = request.describe()
        final = reply.reading
        raw = Folio(tuple(g for stroke in reply.strokes for g in stroke.surface.cells))
        words, stop, text = reply.feedback, reply.stop, reply.text
        route = "Qwen3-VL-2B-Instruct"
    elif engine == "own":
        full = prompt_page(joint, view, prompt, task)
        if any(joint.known(g) is None for g in full.cells):
            from .stream_visible_decode import Writer

            writer = Writer.load("native", device=device)
            try:
                actual = (
                    writer.render(view, prompt, limit=limit, output=notify)
                    if task == "ask"
                    else writer.render(full, limit=limit, output=notify)
                )
                raw, final = actual.physical(), actual.visual
                words, stop, text = actual.result.actions, actual.result.stop, actual.result.raw
                route = "native with illustration adapter"
            finally:
                writer.agent.close()
        else:
            from .stream_selection_base import frozen
            from .stream_intermediate import NativePen

            net, meta = frozen(device)
            # Do not silently drop a source glyph from the language context.
            if (
                len(codec.encode(joint.alphabet.spelling.bytes(full).decode())) + limit + 4
                > net.cfg.context
            ):
                raise ValueError(
                    "Request exceeds the native window. Use a shorter passage or answer limit."
                )
            answer = NativePen(joint, net, codec).generate(full, limit=limit, listen=notify)
            raw, final = answer.before, answer.visual
            words, stop, text = answer.ids, answer.stops, answer.text
            controls.update(meta)
            route = "native"
    else:
        raise ValueError("Choose own or partner for generation")
    if len(marks) != len(words) or sum(m["size"] for m in marks) != len(raw):
        raise ArithmeticError("The answer events do not match the feedback")
    return final, raw, dict(model=route, stop=stop, text=text, feedback=words, marks=marks, **controls)


def run(options):
    t = perf_counter()
    codec, joint = lexicon()
    face = outlines() if options.outlines else None
    reader = None
    files = {}
    pictures = options.pictures_only

    def page(prefix):
        nonlocal reader

        def get(name):
            return getattr(options, prefix + name, None)

        def blob(p, limit):
            if p.stat().st_size > limit:
                raise ValueError("File too large")
            return p.read_bytes()

        if get("scan") is not None:
            if reader is None:
                reader = OpenPrint.load(illustrated=options.illustrated, device=options.device)
            return observe(reader, blob(get("scan"), 24 << 20), options.confidence)
        if get("frames") is not None:
            paths = get("frames")
            if len(paths) > 256 or sum(p.stat().st_size for p in paths) > 64 << 20:
                raise ValueError("Frame limit exceeded")
            return direct(joint, frames=[p.read_bytes() for p in paths], outlines=face)
        if get("stream") is not None:
            return direct(joint, stream=blob(get("stream"), 64 << 20), outlines=face)
        if get("text") is not None:
            return direct(joint, text=get("text"), outlines=face)
        return None

    source = page("")
    question = page("question_")
    report = dict(
        task=options.task,
        pictures_only=pictures,
        source=describe(joint, source, "source", files, pictures),
    )
    if question:
        report["question"] = describe(joint, question, "question", files, pictures)
    prepared = perf_counter()
    if options.task == "quote":
        answer, edges, selection = select(joint, source, question, options.model, options.device)
        files["answer.edge"] = edges
        report["answer"] = selection
        if pictures:
            selection.pop("estimates", None)
            selection.pop("projection", None)
    elif options.task == "read":
        answer = source.visible.visual
        report["answer"] = dict(stop="page")
    else:
        answer, raw, r = speak(
            joint, codec, source, question, options.task, options.model, options.device, options.limit
        )
        save(joint, files, "actions", raw, pictures)
        if pictures:
            r.pop("text", None)
            r.pop("feedback", None)
        report["answer"] = r
    complete = perf_counter()
    # Never redraw an observed crop. The optional outline renderer expands
    # only canonical language emissions whose original form is an escape.
    display = face.display(joint, answer) if face and options.task not in ("read", "quote") else answer
    save(joint, files, "answer", display, pictures)
    report["answer"].update(cells=len(answer), visual=display.fingerprint, canonical=answer.fingerprint)
    report["files"] = {name: h(b) for name, b in files.items()}
    report["seconds"] = dict(
        input=prepared - t, answer=complete - prepared, display=perf_counter() - complete
    )
    return report, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for question in (False, True):
        p = parser.add_mutually_exclusive_group(required=not question)

        def flag(kind):
            return "--" + ("question-" if question else "") + kind

        p.add_argument(
            "--question" if question else "--text", dest="question_text" if question else "text"
        )
        p.add_argument(flag("scan"), type=Path)
        p.add_argument(flag("stream"), type=Path)
        p.add_argument(flag("frames"), nargs="+", type=Path)
    parser.add_argument("--task", choices=("read", "quote", "ask", "answer-en", "answer-zh", "en", "zh"))
    parser.add_argument("--model", choices=("own", "partner", "glyphs", "complete"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.0,
        help="Keep original crops below this uncalibrated joint score",
    )
    parser.add_argument("--limit", type=int, help="Maximum output actions, including end")
    parser.add_argument(
        "--outlines",
        action="store_true",
        help="Display rare characters using a verified typeface when available",
    )
    parser.add_argument(
        "--illustrated",
        action="store_true",
        help="Protect detected inline pictures before projecting a transcription",
    )
    parser.add_argument(
        "--pictures-only", action="store_true", help="Emit only visual files, geometry and timing"
    )
    parser.add_argument("--output", type=Path, required=True, help="New local directory")
    opts = parser.parse_args()
    prompt = any(
        getattr(opts, "question_" + k) is not None for k in ("text", "scan", "stream", "frames")
    )
    opts.task = opts.task or ("quote" if prompt else "read")
    opts.model = opts.model or ("glyphs" if opts.task == "quote" else "own")
    if opts.output.exists() or not 0 <= opts.confidence <= 1:
        parser.error("Use a new directory and a threshold between zero and one")
    if prompt and opts.task in ("read", "zh", "en"):
        parser.error("This task takes the source alone")
    if not prompt and opts.task in ("quote", "answer-en", "answer-zh"):
        parser.error("Provide the question")
    if opts.task != "read" and (opts.task == "quote") != (opts.model in ("glyphs", "complete")):
        parser.error("Choose glyphs or complete for quotation and own or partner for generation")
    if opts.task == "read" and opts.model != "own":
        parser.error("Use the built-in reader for transcription")
    if opts.limit is None:
        opts.limit = 48 if opts.task.startswith("answer-") else 192
    if not 1 <= opts.limit <= 512:
        parser.error("Use an output limit between 1 and 512")
    if (opts.illustrated or opts.confidence) and not (opts.scan or opts.question_scan):
        parser.error("Thresholds and region detection apply to whole scans")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        report, payload = run(opts)
        opts.output.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=opts.output.parent) as tmp:
            folder = Path(tmp)
            for name, blob in payload.items():
                (folder / name).write_bytes(blob)
            (folder / "reading.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf8"
            )
            if opts.output.exists():
                raise FileExistsError(opts.output)
            folder.rename(opts.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    terminal = {
        "directory": str(opts.output),
        "task": opts.task,
        "stop": report["answer"]["stop"],
        "cells": report["answer"]["cells"],
    }
    if not opts.pictures_only:
        if opts.task == "read":
            terminal["text"] = report["source"]["projection"]["text"]
        elif opts.task != "quote":
            terminal["text"] = report["answer"].get("text")
    print(json.dumps(terminal, ensure_ascii=False))


if __name__ == "__main__":
    main()
