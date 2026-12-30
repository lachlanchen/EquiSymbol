"""Open an uncut picture once and save a checkable visual report for each question."""

from __future__ import annotations
import argparse
from hashlib import sha256
from html import escape
import io
import json
import os
from pathlib import Path
from PIL import Image, ImageOps
import torch

from . import field
from .field_system import FAILED
from .whole_page import Reader

LIMIT = 64 << 20
STYLES = """
* { box-sizing:border-box }
body { margin:0; background:#edece5; color:#1d3733; font:16px/1.48 system-ui,sans-serif }
main { max-width:1080px; margin:auto; padding:24px clamp(14px,4vw,40px) 64px }
header,footer,section { margin:0 0 22px }
header { border-top:4px solid #155347; padding-top:18px }
h1,h2,p,div { margin:0; overflow-wrap:anywhere; min-width:0 }
h1 {font:500 clamp(27px,4vw,46px)/1.1 Georgia,serif; margin-bottom:14px; letter-spacing:-.02em}
h2 {font:600 clamp(18px,2.3vw,24px)/1.36 system-ui,sans-serif; margin:5px 0 18px; white-space:pre-wrap}
.kicker {font:600 12px/1.5 system-ui,sans-serif; color:#33685c; letter-spacing:.07em; text-transform:uppercase}
section {background:#fff; border:1px solid #d2d6cb; padding:clamp(14px,3vw,26px); border-radius:14px}
.columns {display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:24px}
img {display:block; max-width:100%; height:auto}
.ink {margin:5px 0 18px; border:1px solid #dbdfd6; padding:8px; width:max-content; max-width:100%; background:white}
.ink img {max-height:290px; object-fit:contain}
.map {position:relative; width:100%; outline:1px solid #b6c5bb; display:block; margin-top:8px}
.map img {width:100%;height:auto}
.box {position:absolute; background:rgba(255,185,53,.35); outline:1px solid #a7430b; pointer-events:none}
.answer {white-space:pre-wrap;font:500 23px/1.22 Georgia,serif; margin:8px 0 22px;color:#152827}
.note,footer {font-size:14px;color:#45605d} .note {margin-top:12px}
a {color:#18594f;text-underline-offset:3px}
.warn {background:#fff2d5; color:#6d4112; padding:14px;margin:10px 0}
details {padding-top:10px} summary {cursor:pointer; font-weight:550}
code {font-size:12px;overflow-wrap:anywhere}
@media(max-width:680px){.columns {grid-template-columns:minmax(0,1fr);gap:14px}}
@media print { body {background:white} section {break-inside:avoid} .box{print-color-adjust:exact} }
"""


def preview(raw):
    with Image.open(io.BytesIO(raw)) as original:
        if original.width * original.height > 72_000_000:
            raise ValueError("Page exceeds 72 megapixels")
        img = ImageOps.exif_transpose(original)
        w, h = img.size
        img.thumbnail((1600, 2000), Image.Resampling.LANCZOS)
        if "A" in img.getbands() or "transparency" in img.info:
            ink = img.convert("RGBA")
            img = Image.new("RGB", ink.size, "white")
            img.paste(ink, mask=ink.getchannel("A"))
        # Rebuild the preview without camera metadata or a filename.
        canvas = Image.new("RGB", img.size, "white")
        canvas.paste(img.convert("RGB"))
        f = io.BytesIO()
        canvas.save(f, "JPEG", quality=91, subsampling=0)
    return f.getvalue(), [w, h]


def coordinates(boxes, size):
    w, h = size
    items = []
    for x, y, u, v in boxes or ():
        if x == y == u == v == 0:
            continue
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            raise ValueError("Returned address outside the pictured page")
        items.append(
            f'<span class="box" style="left:{100*x/w:.6f}%;top:{100*y/h:.6f}%;width:{100*(u-x)/w:.6f}%;height:{100*(v-y)/h:.6f}%"></span>'
        )
    return "".join(items)


def links(data):
    return " · ".join(
        f'<a download href="{escape(p)}">Frame {i}</a>'
        for i, p in enumerate(data["frames"], 1)
    )


def html(record):
    n = record["parameters"]
    display = f"{n:,} parameters · {record['camera']} · {record['length']:,} marks"
    policy = "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:; base-uri 'none'; form-action 'none'"
    body = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{policy}">
<title>Read the print · EquiSymbol</title><style>{STYLES}</style><main>
<header><p class="kicker">EquiSymbol &nbsp; / &nbsp; Scan review</p>
<h1>Read the print</h1>
<p>{escape(display)}</p>
<p class="note">The reader proposes a passage. Check the highlighted print before relying on a name, amount or date. A visible passage can answer the wrong question.</p></header>"""
    ]
    for i, item in enumerate(record["answers"], 1):
        q = escape(item["question"])
        body.append(
            f'<section><p class="kicker">Question {i:02d}</p><h2>{q}</h2><div class="columns"><div>'
        )
        if item["status"] == "ok":
            txt = item["spelling"]["text"]
            if txt is None:
                holes = len(item["spelling"]["holes"])
                body.append(
                    f'<p class="warn">The spelling has {holes} unresolved marks. Inspect the strokes below.</p>'
                )
            else:
                body.append(
                    f'<div class="kicker">Proposed spelling</div><p class="answer">{escape(txt)}</p>'
                )
            for k, name in [("source", "Original cuts"), ("answer", "Working shapes")]:
                data = item[k]
                body.append(
                    f'<p class="kicker">{name}</p><div class="ink"><img alt="{name}" src="{escape(data["preview"])}"></div>'
                )
            body.append(
                f'<p>Marks {item["start"]+1}–{item["end"]} in reading order</p>'
            )
            body.append("<details><summary>Reuse these marks</summary>")
            for k, label in [("source", "Observed"), ("answer", "Model")]:
                body.append(f"<p>{label} · {links(item[k])}</p>")
            signal = item["spelling"].get("field")
            if signal:
                body.append(f'<a download href="{escape(signal)}">Balanced symbols</a>')
            body.append("</details>")
        else:
            body.append(
                f'<p class="warn">No answer available. {escape(item["reason"])}</p>'
            )
        spots = coordinates(item.get("locations"), record["dimensions"])
        title = "Source marks in amber" if spots else "Supplied page"
        body.append(
            f'</div><div><p class="kicker">{title}</p><a href="page.jpg" class="map"><img alt="Preview of the supplied page" src="page.jpg">{spots}</a></div></div></section>'
        )
    if record["page"]:
        body.append(
            '<section><details><summary>Full page in reading order</summary><p class="note">Numbered frames preserve the individual marks for reuse. Each row gives the original observations and the model’s working layer.</p>'
        )
        for row in record["page"]:
            body.append(
                f'<p>Marks {row["start"]+1}–{row["end"]} &nbsp; {links(row["observed"])} · {links(row["working"])}</p>'
            )
        body.append("</details></section>")
    body.append(
        f'<footer>Local report · <a href="result.json">Coordinates, tokens and checksums</a><p>Input SHA-256 &nbsp; <code>{record["input"]}</code></p></footer></main></html>'
    )
    return ("\n".join(body) + "\n").encode()


def question(model, q):
    if isinstance(q, str):
        if not q.strip() or len(q) > 8192 or "\0" in q:
            raise ValueError("Expected a nonempty question")
        return q, q
    if isinstance(q, bytes):
        page = model.open(q)
        if not 1 <= len(page) <= 960:
            raise ValueError("The pictured question is empty or too long")
        return page.slice(0, len(page)), "Pictured question"
    raise TypeError("Use a typed or pictured question")


@torch.inference_mode()
def answer(model, receipt, raw, questions, output):
    if not 0 < len(raw) <= LIMIT or not 1 <= len(questions) <= 32:
        raise ValueError("Supply one page up to 64 MiB and 1–32 questions")
    book = field.Pages()
    picture, dimensions = preview(raw)
    book.files["page.jpg"] = picture

    def failure(label):
        return dict(status="unavailable", stop="missing", reason=label)

    try:
        page = model.open(raw)
    except ValueError as exc:
        if str(exc) not in FAILED:
            raise
        page = None
    result = dict(
        input=sha256(raw).hexdigest(),
        model=receipt,
        parameters=model.inventory()["parameters"],
        camera=page.camera if page is not None else "unreadable",
        dimensions=dimensions,
        length=len(page) if page is not None else 0,
        answers=[],
        page=[],
    )
    if result["length"]:
        result["page"] = field.parts(page, book)
    for i, item in enumerate(questions):
        title = item if isinstance(item, str) else "Pictured question"
        if not result["length"]:
            y = failure("The camera did not recover a readable page.")
        else:
            try:
                query, title = question(model, item)
                response = page.ask(query)
            except ValueError as exc:
                if str(exc) not in (
                    *FAILED,
                    "The pictured question is empty or too long",
                ):
                    raise
                y = failure("The reader could not resolve this question.")
            else:
                if response["status"] != "ok":
                    y = failure("The reader returned no interval.")
                    y["status"] = response["status"]
                else:
                    y = field.quote(response, book, f"reply-{i:03}", True, True)
        y["question"] = title
        y["query_hash"] = sha256(
            item.encode() if isinstance(item, str) else item
        ).hexdigest()
        result["answers"].append(y)
    book.files["index.html"] = html(result)
    book.commit(Path(output), result)
    return result


def file(path):
    with path.open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Input exceeds 64 MiB")
    return raw


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--page", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--ask", action="append", default=[], metavar="QUESTION")
    p.add_argument("--questions", type=Path, help="JSON list of typed questions")
    p.add_argument("--pictured", type=Path, action="append", default=[], metavar="FILE")
    p.add_argument("--out", type=Path, required=True)
    x = p.parse_args(argv)
    os.umask(0o077)
    if x.out.exists() or x.out.is_symlink():
        p.error("Choose a new report folder")
    qs = x.ask[:]
    if x.questions:
        strings = json.loads(file(x.questions).decode())
        if not isinstance(strings, list) or not all(
            isinstance(q, str) for q in strings
        ):
            p.error("The questions file must contain a list of strings")
        qs.extend(strings)
    qs.extend(file(y) for y in x.pictured)
    if not 1 <= len(qs) <= 32:
        p.error("Supply 1–32 questions in total")
    torch.set_num_threads(1)
    if x.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.73, 0)
    model = Reader.load(
        x.manifest, x.sha256, device="cuda:0" if x.device == "cuda" else "cpu"
    )
    result = answer(model, x.sha256, file(x.page), qs, x.out)
    print(
        json.dumps(
            dict(
                report=str(x.out / "index.html"),
                questions=len(qs),
                marks=result["length"],
                stops=[y["stop"] for y in result["answers"]],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
