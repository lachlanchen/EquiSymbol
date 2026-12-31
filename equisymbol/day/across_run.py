"""Ask one question across two English passages and save both rounds of visible ink."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

from .. import glyphs, paragraph_png
from . import across


def unpack(r):
    """Check native packets including the physical source of a corrected word."""
    if (
        r["native"] is not True
        or r["reader"] != across.KEY
        or r["release"] != across.PIN
        or r["used_previous"]
        or r["offered_previous"]
    ):
        raise ArithmeticError("Unexpected reader")
    data = glyphs._decode(r["blobs"])
    strips = {k: glyphs.Strip._unpack(v, data) for k, v in r["strips"].items()}
    no = r["action"] == "declined"
    if (
        not {"page", "question"} <= strips.keys()
        or no == ("answer" in strips)
        or len(r["locations"])
        != {
            "declined": 0,
            "literal": 0,
            "read": 1,
            "complement": 1,
            "quote": 1,
            "sum": 2,
            "difference": 2,
        }.get(r["action"])
        or any(
            (loc["kind"] == "quote") != (r["action"] == "quote")
            for loc in r["locations"]
        )
    ):
        raise ArithmeticError("Inconsistent reply or missing evidence")
    page = strips["page"].ink.cells
    view = strips.get("view", strips["page"]).ink.cells
    if len(page) != len(view) or r["changed"] != [
        j for j, (a, b) in enumerate(zip(page, view)) if a != b
    ]:
        raise ArithmeticError("The working page lost its source coordinates")
    for j, loc in enumerate(r["locations"], 1):
        a, b = loc["start"], loc["stop"]
        if not 0 <= a < b <= len(page):
            raise ArithmeticError("A source location is outside the original")
        if loc["kind"] == "quote":
            evidence = strips.get("original", strips["answer"])
            if strips["answer"].ink.cells != view[a:b]:
                raise ArithmeticError("The quotation differs from the reading")
        elif loc["kind"] == "operand":
            evidence = strips.get(f"operand{j}")
            if evidence is None and page[a:b] != view[a:b]:
                raise ArithmeticError("The operand has no source")
        else:
            raise ArithmeticError("Unknown source location")
        if evidence and evidence.ink.cells != page[a:b]:
            raise ArithmeticError("The recorded source marks changed")
    extra = {}
    for width, ident in r.get("paragraphs", {}).items():
        if (
            no
            or width not in ("8", "14")
            or paragraph_png.load(data[ident], limit=4096) != strips["answer"].ink
        ):
            raise ArithmeticError("The answer sheet is inconsistent")
        extra[f"answer-{width}.png"] = data[ident]
    report = {k: v for k, v in r.items() if k not in ("blobs", "earlier", "handoff")}
    return glyphs.Reading(report, strips, None), extra


@dataclass(frozen=True)
class Pair:
    first: glyphs.Reading
    second: glyphs.Reading | None
    handoff: dict
    sheets: dict[str, dict[str, bytes]]

    @property
    def answer(self):
        """Only the second reading can supply the final answer."""
        return self.second.answer if self.second else None

    def save(self, directory):
        """Export both inputs, exact intermediate ink and replies in a new private folder."""
        dest = Path(directory)
        dest.mkdir(mode=0o700)
        files = {}
        for side, item in (("first", self.first), ("second", self.second)):
            if item is None:
                continue
            sub = item.save(dest / side)
            glyphs.material(sub, self.sheets[side])
            files[side] = {
                p.name: glyphs.digest(p.read_bytes()) for p in sorted(sub.iterdir())
            }
        glyphs.material(
            dest,
            {
                "handoff.json": glyphs._json(
                    dict(release=across.PIN, handoff=self.handoff, files=files)
                )
            },
        )
        return dest

    @classmethod
    def receive(cls, r):
        first, one = unpack(r.get("earlier", r))
        q = first.strips["question"]
        a = first.answer
        if a is None or len(a) + 1 + len(q) > 256:
            status = "declined" if a is None else "full"
            if "earlier" in r or r["handoff"] != dict(status=status, steps=1):
                raise ArithmeticError("Unexpected second question")
            return cls(first, None, r["handoff"], {"first": one})
        if "earlier" not in r:
            raise ArithmeticError("Missing second question")
        second, two = unpack(r)
        submitted = second.strips["question"]
        wanted = a.ink.cells + across.marks(" ").cells + q.ink.cells
        if submitted.ink.cells != wanted or r["handoff"] != dict(
            status="sent",
            steps=2,
            start=0,
            stop=len(a),
            length=len(wanted),
            strip=glyphs.digest(a.eqg),
            question=glyphs.digest(q.eqg),
            submitted=glyphs.digest(submitted.eqg),
        ):
            raise ArithmeticError("Changed marks between readings")
        return cls(first, second, r["handoff"], {"first": one, "second": two})


class Reader:
    """One reader with no answer memory. Paths select files and strings are typed words."""

    def __init__(self):
        self.desk = across.Desk()

    def ask(self, first, second, question):
        row = dict(mode="lens", reader=across.KEY, previous=None)
        sources = {}
        for key, value in (("page", first), ("second", second), ("question", question)):
            if isinstance(value, glyphs.PDFPage):
                value, sources[key] = value.raster()
            row[key] = glyphs._input(value)
        pair = Pair.receive(self.desk.answer(row))
        if sources:
            pair.first.record["documents"] = sources
        return pair


def run(argv):
    p = argparse.ArgumentParser(
        prog="ilm-across ask",
        description=__doc__,
        allow_abbrev=False,
        epilog="Use pictures, EQG, paragraph PNGs, UTF-8 .txt, or .json native IDs. "
        "For a PDF, give a file and its page number. A refusal on the first page ends the reading.",
    )
    for key in ("first", "second", "question"):
        choice = p.add_mutually_exclusive_group(required=True)
        choice.add_argument("--" + key, metavar="TEXT")
        choice.add_argument("--" + key + "-file", metavar="FILE", type=Path)
        if key != "question":
            p.add_argument(
                "--" + key + "-number",
                metavar="N",
                type=int,
                help="Page of a trusted PDF, starting at 1",
            )
    p.add_argument(
        "--out", type=Path, required=True, help="New folder for both readings"
    )
    args = p.parse_args(argv)
    base = Path(os.environ.get("ILM_CALLER_DIRECTORY", os.getcwd()))
    dest = base / args.out
    if dest.exists() or dest.is_symlink() or not dest.parent.is_dir():
        p.error("Choose a new folder within an existing directory")

    def source(key):
        name = getattr(args, key + "_file")
        n = getattr(args, key + "_number", None)
        if n is not None:
            if not name or n < 1:
                p.error("Choose a PDF file and a positive page number")
            return glyphs.PDFPage(base / name, n)
        if name and name.suffix.lower() == ".pdf":
            p.error("Specify a page number for the PDF")
        return base / name if name else getattr(args, key)

    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import torch

        torch.set_num_threads(1)
        result = Reader().ask(*(source(k) for k in ("first", "second", "question")))
        result.save(dest)

        def line(x, side):
            if x is None:
                return None
            return dict(
                action=x.record["action"],
                text=x.answer.text if x.answer else None,
                eqg=str(dest / side / "answer.eqg") if x.answer else None,
            )

        print(
            json.dumps(
                dict(
                    first=line(result.first, "first"),
                    second=line(result.second, "second"),
                    handoff=result.handoff,
                    receipt=str(dest / "handoff.json"),
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0
    except (ValueError, RuntimeError, ArithmeticError, OSError, IndexError) as exc:
        print(f"Could not read or save the pages. {exc}", file=sys.stderr)
        return 1
