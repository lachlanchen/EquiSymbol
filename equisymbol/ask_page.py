"""Read a picture or a glyph stream with the local mixed-input reader."""

from __future__ import annotations

import argparse
from html import escape
import json
import os
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw

from . import reading_switch as switch


def field(args, name):
    text = getattr(args, name)
    path = getattr(args, name + "_file")
    if text is not None:
        return text
    if not path.is_file() or not 0 < path.stat().st_size <= 32 << 20:
        raise ValueError("Use one nonempty file up to 32 MiB")
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, list):
            raise ValueError("Use a JSON array of native content IDs")
        return value
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8-sig")
    return path.read_bytes()


def overlay(raw, region):
    view = raw.convert("RGBA")
    layer = Image.new("RGBA", view.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for a, b, x, y in region:
        if not (0 <= a < x <= raw.width and 0 <= b < y <= raw.height):
            raise ValueError("Evidence outside original image")
        draw.rectangle((a, b, x - 1, y - 1), fill=(250, 184, 21, 88))
        draw.line((a, y - 1, x - 1, y - 1), fill=(164, 73, 4, 225))
    return Image.alpha_composite(view, layer)


def review(out, page, question, reading):
    reply = reading.reply
    item = reply.save(out)
    status = reading.record()
    p = switch.observe(page)
    q = switch.observe(question)
    if reply.region:
        if p.marks is not None:
            raise ArithmeticError("A photograph is needed to verify original boxes")
        for mark, rect in zip(reply.original.ink.cells, reply.region, strict=True):
            if p.source.crop(rect).convert("RGBA").tobytes() != mark.rgba:
                raise ArithmeticError("The reported mark is not the original crop")
    for name, t in (("page", p), ("question", q)):
        picture = t.picture()
        if name == "page" and reply.region:
            picture = overlay(picture, reply.region)
        picture.save(out / (name + ".png"))
        if t.marks is not None:
            (out / (name + ".eqg")).write_bytes(t.marks.payload)
    (out / "reading.json").write_text(
        json.dumps(status, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    small = reply.engine == "native"
    label = "EquiSymbol Lines" if small else "Qwen3-VL-2B"
    if reply.stop == "limit":
        note = "The model reached its output limit. The answer may be unfinished."
    elif reply.stop == "rejected":
        note = "The line reader could not use this input. Try a shorter question or a clearer page."
    elif reply.answer is None:
        note = "The model returned no visible marks."
    elif not small:
        note = "Generated from the picture. Check against the page. No source locations were inferred."
    elif reply.region:
        note = "Check the amber marks on the page against the proposed spelling."
    elif reply.span is not None:
        note = "The answer points to marks in the input stream."
    else:
        note = "The reader chose an answer from its learned vocabulary. There is no quotation."
    sections = []
    for name, title in (
        ("original", "Source marks" if reply.span is not None else "Answer marks"),
        ("answer", "Answer stream"),
    ):
        if name not in item["files"] or (name == "original" and reply.span is None):
            continue
        sections.append(
            f'<h3>{title}</h3><img src="{name}.png" alt="{title}"><a download href="{name}.eqg">Save glyphs</a>'
        )
    answer = "No exact spelling" if reply.text is None else reply.text
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'">
<title>One page · EquiSymbol</title>
<style>
*{{box-sizing:border-box}}body{{background:#fcfaf4;color:#132e39;font:17px/1.45 system-ui;margin:auto;max-width:1360px;padding:clamp(16px,3vw,44px)}}
header{{display:flex;align-items:baseline;justify-content:space-between;gap:12px;border-bottom:1px solid #aac0bc;padding-bottom:16px;flex-wrap:wrap}}
header b{{letter-spacing:.14em;font-size:13px}}header span,h3,a{{color:#07645b;font-size:15px}}
main{{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,3fr);gap:5vw}}h1{{font:normal clamp(24px,3.6vw,54px)/1.16 Georgia,serif;overflow-wrap:anywhere;white-space:pre-wrap}}
h3{{margin:1.6em 0 .6em}}img{{display:block;height:auto;max-width:100%;background:white;outline:1px solid #e2e1db}}
a{{display:inline-block;padding:9px 0}}p{{max-width:34em}}@media(max-width:730px){{main{{display:block}}h1{{font-size:34px}}}}
</style>
<header><b>EQUISYMBOL</b><span>{label} · {escape(reply.stop)}</span></header>
<main><section><h3>Question</h3><img src="question.png" alt="Question marks">
<h1 dir="auto">{escape(answer)}</h1><p>{escape(note)}</p>{''.join(sections)}
<p><a href="reading.json">Reader decision and output</a></p></section>
<section><h3>Page</h3><a href="page.png" style="padding:0"><img src="page.png" alt="Input page"></a></section></main></html>"""
    (out / "index.html").write_text(body, encoding="utf8")
    return status


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(
        description="Answer a short question on one page and save an offline visual reading."
    )
    for name, spelling in (("page", "page"), ("ask", "question")):
        group = p.add_mutually_exclusive_group(required=True)
        group.add_argument("--" + name, metavar="TEXT", help="Typed " + spelling)
        group.add_argument(
            "--" + name + "-file",
            type=Path,
            metavar="FILE",
            help="Picture, text file, JSON IDs, framed PNG, EQG or EQW",
        )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New folder for the reading and pictures",
    )
    p.add_argument("--cpu", action="store_true", help="Use the native model only")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new directory")
    page = field(args, "page")
    question = field(args, "ask")
    for source in page, question:
        switch.observe(source)
    # The workstation shares its first GPU. Keep the advisory lock until exit.
    if not args.cpu:
        lock = switch.ROOT.parent / "ImagizedLanguageModel/artifacts/ilm_gpu0.lock"
        if lock.is_file():
            import fcntl

            owner = lock.open("rb")
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                p.error(
                    "The workstation GPU is busy. Use --cpu to run the native reader."
                )
    start = perf_counter()
    core = switch.Reader.load(
        device="cpu" if args.cpu else "cuda:0", native_only=args.cpu
    )
    t = perf_counter()
    decision = core.ask(question, page)
    status = review(args.out, page, question, decision)
    print(
        json.dumps(
            dict(
                engine=status["reply"]["engine"],
                decision=decision.decision,
                stop=decision.reply.stop,
                answer=decision.reply.text,
                marks=switch.card(decision.reply.answer),
                file=str((args.out / "index.html").resolve()),
                restore_seconds=t - start,
                elapsed_seconds=perf_counter() - start,
            ),
            ensure_ascii=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
