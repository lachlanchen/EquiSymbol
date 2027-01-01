"""Read into aligned glyphs. The source, the interpretation and every cut are exportable."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

from . import reading_room as room
from .. import glyphs as g, paragraph_png, paired_stream


@dataclass(frozen=True)
class Cells:
    observed: g.Strip
    proposed: g.Strip
    page: bytes | None
    record: dict

    @classmethod
    def receive(cls, r):
        if (
            r["native"] is not True
            or r["release"] != room.SPEC["pin"]
            or r["reader"] != room.KEY
            or r["action"] != room.KEY
            or r["question_input"] != "none"
            or r["locations"]
            or set(r["strips"]) != {"page", "answer"}
        ):
            raise ValueError("Expected a native reading of one input")
        b = g._decode(r["blobs"])
        original, reading = (
            g.Strip._unpack(r["strips"][k], b) for k in ("page", "answer")
        )
        if len(original) != len(reading) or r["changed"] != [
            i
            for i, (a, z) in enumerate(
                zip(original.ink.cells, reading.ink.cells, strict=True)
            )
            if a != z
        ]:
            raise ArithmeticError("Different number of marks or changes")
        p = None
        for key, k in r.get("paragraphs", {}).items():
            if paragraph_png.load(b[k]) != reading.ink:
                raise ArithmeticError("Returned paragraph is not lossless")
            if p is None or int(key) == max(paragraph_png.CHOICES):
                p = b[k]
        return cls(
            original, reading, p, {key: v for key, v in r.items() if key != "blobs"}
        )

    @property
    def paired(self):
        """Two streams, without a spelling, a question or page layout."""
        if self.record["input"] not in ("image", "paired"):
            return None
        a, b = self.observed.eqg, self.proposed.eqg
        if (
            len(a) + len(b) + paired_stream.HEADER.size + paired_stream.CHECKSUM
            > paired_stream.LIMIT
        ):
            return None
        return paired_stream.pack(a, b)

    def save(self, path):
        path = Path(path)
        files = {**self.observed.files("observed"), **self.proposed.files("proposed")}
        if (pair := self.paired) is not None:
            files["both.eqr"] = pair
        if self.page is not None:
            files["paragraph.png"] = self.page
        files["reading.json"] = g._json(
            dict(files={k: g.digest(v) for k, v in files.items()}, reading=self.record)
        )
        path.mkdir(mode=0o700)
        g.material(path, files)
        return path


class Eye:
    """One CPU reader. Load the camera on the first image that needs cuts."""

    def __init__(self):
        self.desk = room.Desk()

    def read(self, source):
        doc = None
        if isinstance(source, g.PDFPage):
            source, doc = source.raster()
        r = self.desk.answer(dict(reader=room.KEY, mode="lens", page=g._input(source)))
        if doc is not None:
            r["document"] = doc
        return Cells.receive(r)


def convert(args):
    p = argparse.ArgumentParser(prog="equisymbol glyphs", description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--text", metavar="WORDS", help="A short English or Chinese passage"
    )
    choice.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="Image, PDF, TXT, EQG, EQR or a JSON array of native IDs",
    )
    p.add_argument("--page", type=int, help="A trusted PDF page starting at 1")
    p.add_argument("--out", required=True, type=Path, help="A new private folder")
    a = p.parse_args(args)
    base = Path(os.environ.get("ILM_CALLER_DIRECTORY", os.getcwd()))
    dest = base / a.out
    if dest.exists() or dest.is_symlink() or not dest.parent.is_dir():
        p.error("Choose a new directory within an existing folder")
    source = a.text if a.file is None else base / a.file
    ispdf = a.file and a.file.suffix.lower() == ".pdf"
    if a.page is not None:
        if a.page < 1 or not ispdf:
            p.error("Choose a trusted PDF and positive page number")
        source = g.PDFPage(source, a.page)
    elif ispdf:
        p.error("Supply --page for a PDF")
    try:
        import torch

        torch.set_num_threads(1)
        z = Eye().read(source)
        z.save(dest)
        print(
            json.dumps(
                dict(
                    observed=str(dest / "observed.eqg"),
                    proposed=str(dest / "proposed.eqg"),
                    paired=str(dest / "both.eqr")
                    if (dest / "both.eqr").exists()
                    else None,
                    marks=len(z.observed),
                    changed=len(z.record["changed"]),
                    text=z.proposed.text,
                    camera_used=z.record["camera_used"],
                    paragraph=str(dest / "paragraph.png") if z.page else None,
                ),
                ensure_ascii=False,
            )
        )
    except (OSError, ArithmeticError, ValueError) as e:
        print("Could not read this input.", str(e), file=sys.stderr)
        return 1
    return 0
