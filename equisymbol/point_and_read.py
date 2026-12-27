"""Quote a historical illustration on the CPU from a typed or pictured request."""

import argparse
from pathlib import Path
import json
from time import perf_counter
import cv2
import torch

from radial.stream_folio import png
from . import glyph_page, language, named_forms, quote_visually
from .visual_dialogue import atlas_book, point_and_read as pointer, volume


class Quotes:
    def __init__(self, *, book=None, reader=None, camera=None):
        self.book = book or atlas_book.Atlas()
        self.reader = reader or pointer.Reader.load()
        self.camera = glyph_page.public_detector() if camera is None else camera
        self.alphabet = quote_visually.names_for(self.book.entries)

    def ask(self, question):
        start = perf_counter()
        source = language.see(question, camera=self.camera)
        page = source.image
        observed = perf_counter()
        seq, attn = self.reader.read(page, self.alphabet)
        matched = perf_counter()
        title = attn["title"]
        entry = self.book.lookup(title) if title is not None else None
        files = {"question.png": png(page)}
        report = dict(
            operation="point",
            title=None,
            supplied=None,
            focus=attn,
            stop="abstain",
            complete=False,
            atlas=self.book.identity,
            answer=None,
            status="uncertain" if title is None else "title_absent",
        )
        if entry is not None:
            table = volume.table(self.book, entry)[0]
            files["reference.png"] = png(table.render()[0])
            report["sheet"] = dict(
                title=table.title, entries=table.records(), edition="commons"
            )
            answer, extra = named_forms.copy(table, seq)
            report.update(answer=answer, status=answer["status"])
            if extra:
                files.update(extra)
                report.update(complete=True, stop="complete")
        report["clock"] = dict(
            input=observed - start,
            reader=matched - observed,
            quotation=perf_counter() - matched,
        )
        return language._reply(report, files, {"question": source})


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--question")
    group.add_argument("--image", type=Path)
    group.add_argument("--glyphs", type=Path)
    group.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output folder")
    q = (
        language.Pieces.native(tuple(args.ids))
        if args.ids
        else args.image or args.glyphs or args.question
    )
    answer = Quotes().ask(q)
    answer.save(args.out)
    x = answer.report
    print(
        json.dumps(
            dict(
                heading=x["focus"]["title"],
                status=x["status"],
                stop=answer.stop,
                rows=(x["answer"] or {}).get("rows", []),
                out=str(args.out),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
