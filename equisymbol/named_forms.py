"""Return up to three named drawings, in the order of their printed names."""

from dataclasses import asdict
from pathlib import Path
import argparse
import json
from radial.stream_folio import png

from . import language
from .visual_dialogue import atlas_book, named_drawings, reading_edition, volume


def copy(table, sequence):
    image, boxes = table.render()
    status, order, cells = sequence.read(image, boxes)
    info = dict(
        status=status,
        rows=list(order),
        sequence=asdict(sequence),
        cells=[c.digest for c in cells],
    )
    if not cells:
        return info, {}
    packet, indices = table.transmit(cells)
    if indices != order:
        raise ArithmeticError("Changed marks")
    raster, cuts = reading_edition.printed(packet)
    return dict(info, boxes=cuts), {"answer.eqg": packet.payload, "answer.png": raster}


class Quotes:
    """Share one atlas and reader. Explicit heading is the CPU-only mode."""

    def __init__(self, *, book=None, reader=None):
        self.book = book or atlas_book.Atlas()
        self.reader = reader or named_drawings.Reader.load()

    def ask(self, question, *, model=None, heading=None):
        if (model is None) == (heading is None):
            raise ValueError("Give either a resident model or an explicit heading")
        source = language.see(question) if model is None else model.see(question)
        files = {"question.png": png(source.image)}
        title = None
        table = None
        if model is not None:
            from . import reading_recipes

            with model._lock, reading_recipes.writer(
                model._writers.app, "original"
            ) as engine:
                page = reading_edition.question(engine.proc, source.read())
                sheet, status, key = reading_edition.open_entry(
                    engine.net, engine.proc, page, self.book, "commons"
                )
                files["title.eqg"] = key.displayed.payload
                files["title.png"], _ = reading_edition.printed(key.displayed)
                title = key.record()
                if sheet is not None:
                    table = sheet.table
        else:
            entry = self.book.lookup(heading)
            status = "title_absent"
            if entry is not None:
                status = "opened"
                table = volume.table(self.book, entry)[0]
        info = dict(
            operation="named",
            title=title,
            supplied=heading,
            status=status,
            complete=False,
            stop="abstain",
            atlas=self.book.identity,
            answer=None,
        )
        if table is not None:
            files["reference.png"] = png(table.render()[0])
            info["sheet"] = dict(
                title=table.title, entries=table.records(), edition="commons"
            )
            seq, _ = self.reader.recognize(source.image)
            answer, extra = copy(table, seq)
            info.update(answer=answer, status=answer["status"])
            if extra:
                files.update(extra)
                info.update(complete=True, stop="complete")
        return language._reply(info, files, {"question": source})


def main():
    from contextlib import nullcontext
    import torch

    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--question")
    inp.add_argument("--image", type=Path)
    inp.add_argument("--glyphs", type=Path)
    inp.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--heading", help="Supply an atlas entry to run on the CPU")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output directory")
    if args.ids is not None:
        q = language.Pieces.native(tuple(args.ids))
    elif args.glyphs is not None:
        q = language.Source.open(args.glyphs)
    else:
        q = args.image if args.image is not None else args.question
    owner = language.open_model() if args.heading is None else nullcontext()
    with owner as model:
        r = Quotes().ask(q, model=model, heading=args.heading)
        r.save(args.out)
        print(
            json.dumps(
                dict(
                    status=r.report["status"],
                    stop=r.stop,
                    rows=(r.report["answer"] or {}).get("rows", []),
                    out=str(args.out),
                ),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
