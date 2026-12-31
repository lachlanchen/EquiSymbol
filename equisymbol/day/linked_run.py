"""Run the desk's native bilingual reader directly and pass a reply to a new page."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .. import glyphs, linked_question
from . import questions, reader


def receive(result):
    """Verify the reader, the wire packets and the ink at the selected coordinates."""
    if (
        result["native"] is not True
        or result["reader"] != reader.KEY
        or result["release"] != reader.PIN
        or result["offered_previous"]
        or result["used_previous"]
    ):
        raise ValueError("Expected a single reading by the installed bilingual model")
    data = glyphs._decode(result["blobs"])
    strips = {k: glyphs.Strip._unpack(v, data) for k, v in result["strips"].items()}
    no = result["action"] == "declined"
    if (
        not {"page", "question"} <= strips.keys()
        or ("answer" in strips) == no
        or (no and result["locations"])
    ):
        raise ArithmeticError("Incomplete native reply")
    page = strips["page"].ink.cells
    for j, region in enumerate(result["locations"], 1):
        lo, hi = region["start"], region["stop"]
        if not 0 <= lo < hi <= len(page):
            raise ArithmeticError("Selected outside the original page")
        if region["kind"] == "quote":
            source = strips.get("original", strips["answer"])
        elif region["kind"] == "operand":
            source = strips.get(f"operand{j}")
        else:
            raise ArithmeticError("Unknown source interval")
        if source and source.ink.cells != page[lo:hi]:
            raise ArithmeticError("The returned source differs from the selected ink")
    return glyphs.Reading(
        {k: v for k, v in result.items() if k != "blobs"}, strips, None
    )


class Reader:
    """One CPU model. No network, prior prompt, transcription or hidden conversation."""

    def __init__(self):
        self.desk = questions.Desk()

    def ask(self, page, question):
        """Use text, images, native IDs, EQG or a visual strip. Files are Path objects."""
        meta = None
        if isinstance(page, glyphs.PDFPage):
            page, meta = page.raster()
        row = dict(
            mode="lens",
            reader=reader.KEY,
            page=glyphs._input(page),
            question=glyphs._input(question),
            previous=None,
        )
        answer = receive(self.desk.answer(row))
        if meta is not None:
            answer.record["document"] = meta
        return answer

    def follow(self, page, previous, *, before="", after=""):
        """Insert the physical reply, preserving spaces. No reply means no second call."""
        if isinstance(previous, glyphs.Reading):
            if previous.answer is None:
                return None
            previous = previous.answer
        if isinstance(previous, Path):
            previous = glyphs._file(previous)
        if isinstance(previous, glyphs.Strip):
            previous = previous.eqg
        if not isinstance(previous, bytes) or not previous.startswith(b"eqglyph\x01"):
            raise ValueError("Supply an answer strip or saved EQG")
        joined = self.desk.answer(
            dict(
                mode="insert", before=before, after=after, strip=glyphs._input(previous)
            )
        )
        raw = glyphs._decode(joined["blobs"])[joined["strip"]["packet"]]
        reply = self.ask(page, raw)
        start, stop = joined["start"], joined["stop"]
        prompt = reply.strips["question"]
        if (
            prompt.eqg != raw
            or joined["from_packet"] != glyphs.digest(previous)
            or prompt.ink.cells[start:stop] != linked_question.marks(previous).cells
        ):
            raise ArithmeticError("The second reading changed the inserted marks")
        reply.record["insert"] = dict(
            answer=joined["from_packet"],
            start=start,
            stop=stop,
            question=glyphs.digest(raw),
        )
        return reply


def summary(response, path):
    item = response.answer
    return dict(
        action=response.record["action"],
        text=item.text if item else None,
        eqg=str(path / "answer.eqg") if item else None,
        record=str(path / "record.json"),
        insert=response.record.get("insert"),
    )


def run(argv):
    p = argparse.ArgumentParser(
        prog="ilm-link ask",
        allow_abbrev=False,
        description="Read one page, optionally inserting its reply into a question on a second page.",
        epilog="Use an image, .eqg packet, .txt, .json native IDs or a numbered PDF page. "
        "A new question can use an earlier saved answer in --reuse.",
    )
    for key in ("page", "question", "then"):
        group = p.add_mutually_exclusive_group(required=key != "then")
        group.add_argument("--" + key, metavar="TEXT", help="Typed text")
        group.add_argument(
            "--" + key + "-file",
            metavar="FILE",
            type=Path,
            help="Second page" if key == "then" else "Input " + key,
        )
        if key == "question":
            group.add_argument("--reuse", metavar="ANSWER.eqg", type=Path)
        else:
            p.add_argument(
                "--" + key + "-number",
                metavar="N",
                type=int,
                help="Page of a trusted PDF file, starting at 1",
            )
    p.add_argument("--before", help="Text before the first reply. Keep spaces.")
    p.add_argument("--after", help="Text after the first reply. Keep spaces.")
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for the original and returned marks.",
    )
    a = p.parse_args(argv)
    root = Path(os.environ.get("ILM_CALLER_DIRECTORY", os.getcwd()))
    dest = root / a.out
    if dest.exists() or dest.is_symlink() or not dest.parent.is_dir():
        p.error("Give a new directory inside an existing folder")

    def source(key):
        name = getattr(a, key + "_file")
        number = getattr(a, key + "_number", None)
        if number is not None:
            if name is None or number < 1:
                p.error("Give a PDF file and a positive page number")
            return glyphs.PDFPage(root / name, number)
        if name and name.suffix.lower() == ".pdf":
            p.error("Use the PDF as a page and specify its page number")
        return root / name if name else getattr(a, key)

    page, question, second = map(source, ("page", "question", "then"))
    parts = dict(before=a.before or "", after=a.after or "")
    if a.reuse and second is not None:
        p.error("Use --reuse on a single new page")
    if not a.reuse and second is None and (a.before is not None or a.after is not None):
        p.error("Supply a second page or a saved answer")
    try:
        if len(parts["before"]) + len(parts["after"]) >= 256:
            p.error("A question may have at most 256 marks including the answer")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import torch

        torch.set_num_threads(1)
        session = Reader()
        first = (
            session.follow(page, root / a.reuse, **parts)
            if a.reuse
            else session.ask(page, question)
        )
        if second is None:
            first.save(dest)
            result = summary(first, dest)
        else:
            next_reading = session.follow(second, first, **parts)
            dest.mkdir(mode=0o700)
            first.save(dest / "first")
            result = dict(first=summary(first, dest / "first"), second=None)
            if next_reading is not None:
                next_reading.save(dest / "second")
                result["second"] = summary(next_reading, dest / "second")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, ArithmeticError, IndexError) as error:
        print(f"Cannot read or save the request. {error}", file=sys.stderr)
        return 1
