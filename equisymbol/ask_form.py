"""Ask for a single historical form in the illustrated Commons edition, entirely on CPU."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from html import escape
from base64 import b64encode
from pathlib import Path
from time import perf_counter
import json
import cv2
import torch

from equisymbol import quote_visually as public
from equisymbol.visual_dialogue import (
    atlas_book,
    ink,
    reading,
    unavailable_forms as policy,
)
from radial.stream_folio import png


@dataclass
class Reader:
    network: public.quote.Reader
    edition: atlas_book.Atlas
    inventory: policy.Inventory

    @classmethod
    def load(cls):
        book = atlas_book.Atlas()
        return cls(public.load(names=book.entries), book, policy.reference())

    def read(self, question, guard="strongest"):
        """Accept exactly the same input streams as the other local visual readers."""
        if not isinstance(question, reading.Input):
            if isinstance(question, bytes):
                detect = public.layout.detector(path=public.ROOT / public.FILES[2])
                question = reading.take(question, detector=detect)
            else:
                question = reading.take(question)
        q = question.picture()
        start = perf_counter()
        answer = self.network.answer(self.edition, q)
        test = self.inventory.inspect(self.network.selector, q, answer)
        offered = test.returnable(guard)
        payload = answer.assets() if offered else {}
        elapsed = perf_counter() - start
        record = dict(
            status=test.status(guard),
            policy=guard,
            options=test.record(),
            title=answer.opening.title,
            opening=asdict(answer.opening),
            status_before_check=answer.status,
            request=ink.visual_hash(q),
            page=None,
            box=None,
            index=None,
            ink=None,
            choices=answer.decision.scores,
            sources=[],
            atlas=atlas_book.PIN,
            seconds=elapsed,
        )
        files = {
            **payload,
            "question.png": png(q),
            **{"input/" + k: v for k, v in question.assets().items()},
        }
        if answer.sheet is not None:
            table = public.quote.table_for(self.edition, answer.opening.title)
            record.update(
                page=ink.visual_hash(answer.sheet.picture),
                sources=[dict(label=r.label, entries=r.addresses) for r in table.rows],
            )
            files["entry.png"] = png(answer.sheet.picture)
        if offered:
            j = answer.decision.address
            assert table.rows[j].ink == answer.reply
            record.update(box=answer.sheet.boxes[j], index=j, ink=answer.reply.digest)
        record["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
        # Do not leak a rejected drawing as an API result.
        return Receipt(record, files)


@dataclass
class Receipt:
    record: dict
    files: dict[str, bytes]

    def write(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise ValueError("Choose a new directory to preserve prior answers")
        for k, f in self.files.items():
            dest = path / k
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(f)
        (path / "result.json").write_text(
            json.dumps(self.record, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n"
        )
        (path / "index.html").write_text(article(self), encoding="utf-8")


def article(reply):
    """An offline view of this call, including the original drawing and its source."""
    meta = reply.record

    def link(k):
        kind = "image/png" if k.endswith(".png") else "application/octet-stream"
        return "data:" + kind + ";base64," + b64encode(reply.files[k]).decode("ascii")

    def download(k, title):
        return f'<a class="save" href="{link(k)}" download="{k}">{title} ↓</a>'

    def photo(k, alt):
        return f'<img src="{link(k)}" alt="{escape(alt)}">'

    shown = meta["status"] == "quoted"
    heading = escape(meta["title"] or "—")
    lead = {
        "quoted": "Returned form",
        "declined": "Drawing withheld",
        "unknown_caption": "Unrecognised caption",
        "no_reply": "No readable entry",
    }[meta["status"]]
    panel = ""
    if shown:
        label = escape(meta["sources"][meta["index"]]["label"])
        panel = f'<div class="answer">{photo("answer.png",label)}<div><h2>{label}</h2>'
        panel += (
            download("answer.png", "Drawing")
            + download("answer.eqg", "Glyph stream")
            + "</div></div>"
        )
    else:
        message = {
            "declined": "The reader gave enough weight to a caption missing from this entry to withhold its answer. This does not establish a historical absence.",
            "unknown_caption": "The captions could not be matched uniquely to the inventory.",
            "no_reply": "The reader could not locate a usable page for this request.",
        }
        panel = "<p>" + message[meta["status"]] + "</p>"
    sources = []
    for i, item in enumerate(meta["sources"]):
        for row in item["entries"]:
            target = row["page"]
            if not target.startswith("https://commons.wikimedia.org/wiki/File:"):
                raise ValueError("Unverified link")
            tag = ' class="selected"' if i == meta["index"] else ""
            sources.append(
                f'<li{tag}><a href="{escape(target,quote=True)}">{escape(item["label"])}</a><span>{escape(row["license"])}</span></li>'
            )
    book = ""
    if sources:
        book = (
            "<section><h3>Opened page</h3>"
            + photo("entry.png", "All rows of the opened page")
            + "<ol>"
            + "".join(sources)
            + "</ol></section>"
        )
    style = Path(__file__).with_name("form_receipt.css").read_text(encoding="utf-8")
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Character atlas · {heading}</title><style>{style}</style>
<main>
<header>ILM &nbsp; / &nbsp; Character atlas <span>Wikimedia Commons</span></header>
<section class="request"><h3>Question read by the model</h3>{photo("question.png","The question as printed")}</section>
<section class="result"><h1><b>{heading}</b> {lead}</h1>{panel}</section>
{book}
<footer>Policy &nbsp; {escape(meta['policy'])} &nbsp; · &nbsp; {1000*meta['seconds']:.1f} ms for selection and encoding.
<br>Labels and drawings follow the cited edition. The reader can misread a title or return a different period.
</footer>
</main></html>"""


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    for k in ("text", "tokens", "glyphs", "image", "layout"):
        group.add_argument("--" + k, metavar="QUESTION" if k == "text" else "FILE")
    p.add_argument("--policy", choices=policy.POLICIES, default="strongest")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    a = options(argv)
    kind = next(
        k
        for k in ("text", "tokens", "glyphs", "image", "layout")
        if getattr(a, k) is not None
    )
    question = public.input_stream(kind, getattr(a, kind))
    receipt = Reader.load().read(question, a.policy)
    receipt.write(a.out)
    print(
        json.dumps(
            dict(status=receipt.record["status"], view=str(a.out / "index.html")),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
