"""Ask a local language model for a visual answer from type, print or a saved sequence of marks."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable
import torch
import cv2

from .read_lines import Reader, h, lexicon, materials, PIN
from .stream_folio import Folio
from .stream_exchange import dumps, loads
from .stream_ink_sheet import sheet, unpack
from .stream_language_view import framed, VIEWS
from .stream_page_language import PageLanguage
from .stream_partner import REV


def encode(joint, source: Folio, payload, name):
    if not len(source):
        return
    f = dumps(joint.encode(source))
    r = joint.read(loads(f, joint)).cells
    if r.strip_labels() != source.strip_labels():
        raise ArithmeticError("Lost marks in output")
    body = sheet(r)
    if unpack(body).strip_labels() != source.strip_labels():
        raise ArithmeticError("Visual page changed on export")
    payload[name + ".eqg"] = f
    payload[name + ".html"] = body


def ingest(joint, *, text=None, scan=None, stream=None, confidence=0.0, method="learned"):
    if sum(v is not None for v in (text, scan, stream)) != 1:
        raise ValueError("Supply one source")
    if not 0 <= confidence <= 1 or method not in ("learned", "camera"):
        raise ValueError("Check the page reader")
    if scan is not None:
        if len(scan) > 24 << 20:
            raise ValueError("Supply a smaller scan")
        reader = Reader.load("print")
        raw, decision = reader.read(scan, method=method, confidence=confidence)
        blobs, report = reader.archive(raw, decision)
        view = decision.surface(joint)
        report.update(
            source=h(scan),
            kind="print",
            boundary_weights=PIN,
            camera_materials=materials("print"),
            confidence=confidence,
        )
    else:
        blobs = {}
        if text is not None:
            if not isinstance(text, str) or not 0 < len(text) <= 4096:
                raise ValueError("Use a passage of at most 4,096 glyphs")
            view = joint.alphabet.spelling.render(text.encode())
            report = dict(kind="type", source=h(text.encode()))
        else:
            if len(stream) > 64 << 20:
                raise ValueError("Supply a shorter stream")
            if stream.startswith(b"<"):
                view = unpack(stream)
            else:
                view = joint.read(loads(stream, joint)).cells
            report = dict(kind="marks", source=h(stream))
        encode(joint, view, blobs, "reading")
    if not 1 <= len(view) <= 4096:
        raise ValueError("Use a page with 1 to 4,096 glyphs")
    return view, blobs, report


def execute(
    joint,
    model,
    source,
    question,
    *,
    task="ask",
    channel="reading",
    limit=None,
    show: Callable | None = None,
    **options,
):
    t = perf_counter()
    page, files, reading = ingest(joint, **source, **options)
    prompt = joint.alphabet.spelling.render(question.encode()) if question else None
    frame = framed(
        joint, page, prompt, task, channel, source.get("scan") if channel != "reading" else None
    )
    q = frame.prepare(model)
    before = perf_counter()
    if limit is None:
        limit = 48 if task in ("answer-en", "answer-zh") else 192
    seen = []

    def on_step(k, m):
        if k != len(seen):
            raise ArithmeticError("Invalid sequence order")
        seen.append(dict(length=len(m.surface), fingerprint=m.surface.fingerprint, boundary=m.boundary))
        if show:
            show(k, m)

    result = model.generate(q, limit=limit, show=on_step)
    after = perf_counter()
    raw = Folio(tuple(c for mark in result.strokes for c in mark.surface.cells))
    assert len(seen) == len(result.feedback) == len(result.strokes)
    encode(joint, raw, files, "marks")
    encode(joint, result.reading, files, "answer")
    details = dict(
        source=reading,
        input=frame.describe(),
        query=q.describe(),
        task=task,
        language="Qwen3-VL-2B-Instruct",
        revision=REV,
        visual_order=seen,
        feedback=result.feedback,
        limit=limit,
        answer=result.text,
        stop=result.stop,
        files={n: h(b) for n, b in files.items()},
        seconds=dict(prepare=before - t, reply=after - before, export=perf_counter() - after),
    )
    return files, details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--scan", type=Path)
    src.add_argument("--stream", type=Path, help="A saved .eqg or image-only HTML sheet")
    p.add_argument("--question", default="")
    p.add_argument("--task", choices=["ask", "answer-en", "answer-zh", "zh", "en"], default="ask")
    p.add_argument("--view", choices=VIEWS, default="reading")
    p.add_argument("--limit", type=int, help="Maximum number of answer steps, including stop")
    p.add_argument(
        "--confidence",
        type=float,
        default=0.0,
        help="Hold uncertain letters as original images below this score",
    )
    p.add_argument("--method", choices=["learned", "camera"], default="learned")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--output", required=True, type=Path)
    opts = p.parse_args()
    if opts.output.exists() or not 0 <= opts.confidence <= 1:
        p.error("Use a new output directory and a threshold between zero and one")
    if opts.view != "reading" and not opts.scan:
        p.error("Photograph views require --scan")
    if opts.task in ("en", "zh") and opts.question:
        p.error("Use translation without an extra question")
    if (
        opts.task.startswith("answer-") or (opts.view == "photo" and opts.task == "ask")
    ) and not opts.question.strip():
        p.error("Supply --question")
    if opts.limit is not None and not 1 <= opts.limit <= 1024:
        p.error("Use between 1 and 1,024 answer steps")
    if len(opts.question) > 4096:
        p.error("Use a shorter question")
    t = perf_counter()
    if opts.scan or opts.stream:
        path = opts.scan or opts.stream
        if path.stat().st_size > ((24 if opts.scan else 64) << 20):
            p.error("Use a smaller input")
        source = {"scan" if opts.scan else "stream": path.read_bytes()}
    else:
        source = {"text": opts.text}
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    _, joint = lexicon()
    model = PageLanguage.load(joint.alphabet.spelling.tiles, device=opts.device)
    load = perf_counter() - t
    files, data = execute(
        joint,
        model,
        source,
        opts.question,
        task=opts.task,
        channel=opts.view,
        limit=opts.limit,
        method=opts.method,
        confidence=opts.confidence,
    )
    data["seconds"]["load"] = load
    opts.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=opts.output.parent) as temp:
        root = Path(temp)
        for name, value in files.items():
            (root / name).write_bytes(value)
        (root / "answer.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
        )
        root.rename(opts.output)
    print(
        json.dumps(
            dict(answer=data["answer"], stop=data["stop"], output=str(opts.output)), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
