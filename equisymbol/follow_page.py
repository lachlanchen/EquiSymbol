"""Ask successive questions about a single document without passing answer keys.

All decisions come from the local visual reader. The original paper glyphs
and the proposed reading remain separately inspectable and reusable.
"""

import argparse
from dataclasses import dataclass
from html import escape
from io import BytesIO
from PIL import Image
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from radial.stream_folio import Folio, png
from .document_eye import notice
from .page_packets import blob, value, digest, packet, material
from .visual_dialogue import print_run
from .visible_reply import Carrier as Carrier

RELEASES = {
    "english": "976d3b74bf5a4c0117d464266b2b9150a581e7f08bfcef2b08a20b96bcdd8b0e",
    "cited": "6fb94499dea0ce542282d7e88202a8c0968f8b2077e29da9ba696fa3ddf414a3",
    "printed": "234dea3a85064b45a629d6924db2f73b876972dd4fac7df502444506ea4dd4c2",
}
DEFAULT = "cited"


@dataclass(frozen=True)
class Turn:
    record: dict
    files: dict


class Book:
    """One page per reader conversation. Do not share a Book across users."""

    def __init__(self, model, network, paper):
        self.network = network
        self.format, source = value(paper, 4096)
        self.session = model.open(source)
        self.page = None
        self.files = {}
        self.count = 0

    def reset(self):
        self.session.reset()
        self.count = 0

    def ask(self, query):
        start = perf_counter()
        if self.count >= 128:
            raise ValueError("Open this document again after 128 questions")
        # A failed request cannot become the antecedent of another question.
        try:
            channel, question = value(query, 256)
            step = self.session.ask(question)
            original, display = step.output.packets()
            elapsed = perf_counter() - start
            return self.export(channel, step, original, display, elapsed)
        except Exception:
            self.reset()
            raise

    def export(self, channel, step, original, display, elapsed):
        obs = step.observation
        current = step.output
        field = obs.original
        n = len(field)
        keep = {}
        if self.page is None:
            tape = field.stream(0, n)
            boxes = field.region(0, n)
            page = packet(
                "page",
                keep,
                tape,
                photo=None if boxes is None else field.original,
                boxes=boxes,
            )
        else:
            page = self.page
            if n != page["marks"]:
                raise ArithmeticError("Page size changed")
        files = {}
        # The page hypothesis may change with the question on conditioned eyes.
        # Export the realization from this turn. Never replace the user's page.
        proposed = field.stream(0, n, proposed=True)
        if not len(proposed) == n:
            raise ArithmeticError("The model changed the physical address count")
        changed = [
            i
            for i, (x, y) in enumerate(
                zip(field.stream(0, n).cells, proposed.cells, strict=True)
            )
            if x != y
        ]
        projection = None
        if changed:
            projection = packet("view", files, proposed)
            if projection["packet"] == page["packet"]:
                raise ArithmeticError("The optical change was lost")
        question = packet(
            "question", files, Folio(obs.question.cells[-step.question :])
        )
        capture = None
        if self.network in ("printed", "motion") and channel == "image":
            read = self.session.last_picture
            if not read or len(read) != step.question:
                raise ArithmeticError("The question does not match the original marks")
            capture = packet(
                "query-capture",
                files,
                read.source,
                photo=read.original,
                boxes=read.region(0, len(read)),
            )
        actual = packet("source", files, current.source)
        answer = packet("answer", files, current.visible)
        if (
            files["source.eqg"] != original.payload
            or files["answer.eqg"] != display.payload
        ):
            raise ArithmeticError("The release differs from the native answer")
        role = "quote"
        context = None
        if current.word is None:
            left, right = current.left, current.right
            if not (
                0 <= left < right <= n
                and right - left <= 96
                and field.stream(left, right) == current.source
            ):
                raise ArithmeticError("Wrong location")
            regions = page["boxes"][left:right]
            if current.boxes is not None and current.boxes != regions:
                raise ArithmeticError("Mismatched crop coordinates")
            margin0, margin1 = max(0, left - 26), min(n, right + 26)
            crop, marks = print_run.proof(field.stream(margin0, margin1))
            files["context.png"] = png(
                notice.leaf.marked(crop, marks[left - margin0 : right - margin0])
            )
            context = dict(
                start=left,
                stop=right,
                boxes=regions,
                window=[margin0, margin1],
                preview=digest(files["context.png"]),
            )
        else:
            if (
                current.left is not None
                or current.right is not None
                or current.boxes is not None
                or original.payload != display.payload
            ):
                raise ArithmeticError("A bank return cannot claim a passage location")
            role = "learned"
            if self.network == "bilingual" and self.session.engine.declined(step):
                role = "declined"
        context_chars = step.combined - step.question
        prior = bool(step.previous)
        if prior != (context_chars > 0) or step.combined > 256:
            raise ArithmeticError("Inconsistent question history")
        support = None
        if self.network in ("cited", "printed"):
            from .marked_support import select

            t0 = perf_counter()
            place = select(step.probability)
            i, j = place.start, place.stop
            originals = field.stream(i, j)
            strip = packet("support", files, originals)
            with Image.open(
                BytesIO(
                    files.get("page.png")
                    or keep.get("page.png")
                    or self.files["page.png"]
                )
            ) as pic:
                target = page["boxes"][i:j]
                files["page-support.png"] = png(notice.leaf.marked(pic, target))
            support = dict(
                start=i,
                stop=j,
                stream=strip,
                boxes=target,
                mass=place.mass,
                preview=digest(files["page-support.png"]),
                seconds=perf_counter() - t0,
            )
        if self.network == "motion":
            from .story_camera import CHECK as reader_pin
        else:
            reader_pin = RELEASES[self.network]
        record = dict(
            number=self.count + 1,
            network=self.network,
            reader=reader_pin,
            page=page["packet"],
            input=self.format,
            question_format=channel,
            capture=capture,
            page_marks=n,
            view=projection,
            changed=changed,
            question=question,
            turn=step.turns,
            previous=prior,
            support=support,
            location_history=step.turns > 1 and self.session.engine.mode == "motion",
            windows=len(obs.windows),
            evidence=context,
            source=actual,
            answer=answer,
            action=role,
            probability=current.probability,
            read_seconds=elapsed,
        )
        if self.page is None:
            self.page = page
            self.files = keep
        self.count += 1
        return Turn(record, files)


def load(network=DEFAULT):
    """Prefer the separately checked direct constructor when installed."""
    from importlib.util import find_spec

    if network not in RELEASES:
        raise ValueError("This reader is not available")
    if find_spec("equisymbol.direct_release") is not None:
        from .direct_release import MODELS

        if network in MODELS:
            from .direct_reader import load as direct, ROOT

            return direct(
                ROOT / "evidence" / "stream-v1" / "direct-reader" / (network + ".json"),
                pin=MODELS[network],
                reader=RELEASES[network],
            )
    return inherited(network)


def inherited(network=DEFAULT):
    """Restore through the original training releases for reproducibility."""
    if network not in RELEASES:
        raise ValueError("This reader is not available")
    if network == "printed":
        from .desktop_capture import load as printed

        return printed(RELEASES[network], shared=load("cited"))
    if network == "cited":
        from .turn_reader import Reader, DEFAULT as previous

        base = previous.parent / "marked-evidence" / "root"
        return Reader.load(
            root=base, sha256=RELEASES[network], device="cpu", graphs=False
        )
    if network == "english":
        from .turn_reader import Reader
    elif network == "bilingual":
        from .shared_turns import Reader
    else:
        raise ValueError("Unknown reader")
    return Reader.load(sha256=RELEASES[network], device="cpu", graphs=False)


def compact(r):
    """Output always names the channel, even if the bank happens to match the page."""
    return dict(
        number=r["number"],
        previous=r["previous"],
        location_history=r["location_history"],
        action=r["action"],
        text=r["answer"]["text"],
        unknown=r["answer"]["unidentified"],
        span=None
        if not r["evidence"]
        else [r["evidence"]["start"], r["evidence"]["stop"]],
        page=r["page"],
        source=r["source"]["packet"],
        answer=r["answer"]["packet"],
    )


def html(book, turns):
    """Local report with links only to files generated by this call."""
    head = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:">
<title>Answers on the page</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:22px;color:#1b2927;background:#f7f6ef;max-width:1120px;
font:17px/1.52 system-ui,sans-serif}a{color:#11685c;text-underline-offset:3px}p,h2{overflow-wrap:anywhere}
h1{font:normal clamp(35px,4vw,62px)/1.08 Georgia,serif;margin:20px 0}h2{font-weight:550;line-height:1.23;margin:6px 0}
mark{background:#deefd9;border-radius:3px;padding:3px 9px;font-size:.85rem;color:#154d36}
img{max-width:100%;height:auto;display:block;margin:8px 0}section{background:white;padding:clamp(14px,3vw,30px);
border-top:3px solid #256a5a;margin:24px 0}article{display:grid;grid-template-columns:1fr 1fr;gap:18px}
article>*{min-width:0}small,summary{color:#4d5552}summary{cursor:pointer}footer{margin-top:14px}
details{margin-top:10px}.proof{position:relative;width:fit-content;max-width:100%;margin:12px 0}
.scroller{max-width:100%;overflow:auto}.zoom{accent-color:#11685c;width:17px;height:17px;vertical-align:middle}
label{font-size:.95rem;cursor:pointer;padding:5px}.locate summary{margin-bottom:6px}
.zoom:checked~.scroller{max-height:75vh}
.zoom:checked~.scroller .proof{width:max-content;max-width:none}
.zoom:checked~.scroller img{max-width:none}
article{margin-top:18px}.proof img{margin:0}.proof svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.proof rect{stroke:#ed6720;fill:#ffac11;fill-opacity:.19;vector-effect:non-scaling-stroke}
:focus-visible{outline:3px solid #965520;outline-offset:3px}summary{color:#135749}
@media(max-width:700px){article{display:block}body{padding:14px}}
</style>
<header><a href="page.eqg">Original glyphs</a> · <a href="page.png">Open page</a> · <a href="read.json">Details</a></header>
<h1>Answers on the page</h1>
<p>Compare each reading with the original. The model can pick the wrong line or misread a symbol. A learned reply has no quoted source. A proposed passage is a separate prediction and can be wrong.</p>"""
    rows = [head]
    with Image.open(BytesIO(book.files["page.png"])) as original:
        w, h = original.size
    for r in turns:
        z = compact(r)
        n = z["number"]
        p = f"{n:03d}"
        qtext = r["question"]["text"]
        q = (
            f"<h2>{escape(qtext)}</h2>"
            if qtext
            else f'<img src="{p}/question.png" alt="Question">'
        )
        what = {
            "declined": "Reader declined",
            "learned": "Learned reply",
            "quote": "Quotation",
        }[z["action"]]
        prev = (
            "Previous question included" if z["previous"] else "Current question only"
        )
        if z["location_history"]:
            prev += " · location memory active"
        rows.append(
            f"<section><small>Question {n} · {prev}</small>{q}<p><mark>{what}</mark></p>"
        )
        rows.append("<details><summary>Inspect the question</summary>")
        if r.get("capture"):
            rows.append(
                f'<a href="{p}/query-capture.eqg">Marks as supplied</a><img src="{p}/query-capture.png" alt="Question as supplied">'
            )
        rows.append(
            f'<a href="{p}/question.eqg">Question read by the model</a><img src="{p}/question.png" alt="Question glyphs"></details>'
        )
        if r["view"] is not None:
            changes = len(r["changed"])
            rows.append(
                f'<details><summary>Page reading · {changes} different marks</summary><img src="{p}/view.png" alt="Recognized marks in reading order"><a href="{p}/view.eqg">Save the reading as a glyph stream</a><p>Each position corresponds to the same position in the source strip. Compare the images before reusing this reading.</p></details>'
            )
        if z["span"]:
            i, j = z["span"]
            rows.append(
                f'<small>Marks {i+1}–{j} on the input page, in reading order</small><a href="{p}/context.png"><img src="{p}/context.png" alt="Nearby marks with selection highlighted"></a>'
            )
            rows.append(
                f'<details class="locate"><summary>Show the quotation on the full page</summary><input type="checkbox" class="zoom" id="z{n}"><label for="z{n}">View at full size</label><div class="scroller" tabindex="0" role="region" aria-label="Quoted passage"><div class="proof"><img src="page.png" alt="Page as read"><svg viewBox="0 0 {w} {h}" aria-hidden="true">'
            )
            for a, b, c, d in r["evidence"]["boxes"]:
                rows.append(f'<rect x="{a}" y="{b}" width="{c-a}" height="{d-b}"/>')
            rows.append(
                '</svg></div></div><small>Each box locates a quoted glyph. <a href="page.png">Open the full page without boxes</a>.</small></details>'
            )
        label = "Original marks" if z["span"] else "Learned marks"
        words = (
            escape(z["text"])
            if z["text"]
            else "See the shapes above for the complete reading."
        )
        rows.append(
            f'<article><div><a href="{p}/source.eqg">{label}</a><img src="{p}/source.png" alt="{label}"></div><div><a href="{p}/answer.eqg">Reading</a><img src="{p}/answer.png" alt="Glyphs returned"><p dir="auto">{words}</p></div></article>'
        )
        if r["support"]:
            part = r["support"]
            rows.append(
                f'<p><a href="{p}/page-support.png">Check the proposed passage on the page</a> · <a href="{p}/support.eqg">Save the original marks</a></p><img src="{p}/support.png" alt="Proposed passage"><small>Marks {part["start"]+1}–{part["stop"]}. Check the passage before relying on the answer.</small>'
            )
        rows.append("</section>")
    rows.append("<footer>EquiSymbol · Local page reader</footer></html>")
    return "\n".join(rows).encode()


def run(net, network, page, prompts, *, out=None):
    if not 1 <= len(prompts) <= 128:
        raise ValueError("Use 1 to 128 questions on a single page")
    folder = Path(out) if out is not None else None
    if folder is not None:
        if folder.exists() or folder.is_symlink():
            raise FileExistsError("Choose a new folder for this reading")
        folder.parent.mkdir(parents=True, exist_ok=True)
    book = Book(net, network, page)
    responses = []

    def collect(root):
        for request in prompts:
            product = book.ask(request)
            if root:
                dest = root / ("%03d" % product.record["number"])
                dest.mkdir()
                material(dest, product.files)
            responses.append(product.record)

    if folder is None:
        collect(None)
    else:
        temp = TemporaryDirectory(dir=folder.parent)
        with temp as parent:
            root = Path(parent) / "reading"
            root.mkdir(mode=0o700)
            collect(root)
            material(root, book.files)
            report = dict(
                format="EquiSymbol/Questions/1",
                network=network,
                weights=RELEASES[network],
                page=book.page,
                turns=responses,
                offsets="zero_based_end_exclusive",
            )
            data = (
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            ).encode()
            material(root, {"read.json": data, "index.html": html(book, responses)})
            if folder.exists() or folder.is_symlink():
                raise FileExistsError("The output folder already exists")
            root.rename(folder)
    return responses


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--network", choices=sorted(RELEASES), default=DEFAULT)
    page = p.add_mutually_exclusive_group(required=True)
    page.add_argument("--passage", help="Short passage, up to 4096 printed marks")
    page.add_argument(
        "--page", type=Path, help="Local image, .txt, .eqg, .eqp or token list in .json"
    )
    p.add_argument(
        "--ask",
        dest="queries",
        action="append",
        help="Ask in typing order, up to 256 marks",
    )
    p.add_argument(
        "--read",
        dest="queries",
        action="append",
        type=Path,
        help="Read one question file as on --page",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="New private folder for the glyphs, pictures and HTML report",
    )
    a = p.parse_args(argv)
    if not a.queries:
        p.error("Supply at least one --ask or --read question")
    os.umask(0o077)
    try:
        import torch

        torch.set_num_threads(1)
        paper = a.passage if a.page is None else blob(a.page)
        queries = [blob(x) if isinstance(x, Path) else x for x in a.queries]
        results = run(load(a.network), a.network, paper, queries, out=a.out)
        for result in results:
            print(json.dumps(compact(result), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, ArithmeticError) as exc:
        p.exit(2, f"Cannot read page. {exc}\n")


if __name__ == "__main__":
    main()
