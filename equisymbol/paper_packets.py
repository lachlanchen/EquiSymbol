"""Turn a ranked search into a local evidence packet. Every pictured answer is downloadable."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from .document_eye import runtime
from .paper_reader import MATCH, ROOT, Reader, load_file
from .visible_reply import Carrier
from .visual_dialogue import print_run


def _save(files, key, data):
    if key in files:
        raise ValueError("Duplicate evidence address")
    files[key] = data
    return sha256(data).hexdigest()


def _stream(files, name, tape, *, plate):
    if tape.corrections:
        raise ArithmeticError("Glyph stream has damaged symbols")
    result = dict(
        marks=len(tape.ink),
        missing=len(tape.unidentified),
        symbols=list(map(int, tape.addresses)),
        text=None if tape.unidentified else "".join(tape.characters),
        eqg=_save(files, name + ".eqg", tape.payload),
    )
    if plate:
        # The EQG is authoritative even when a drawing does not fit a flat proof sheet.
        try:
            doc, boxes = print_run.proof(tape.ink)
        except ValueError:
            result.update(png=None, boxes=None)
        else:
            data = png(doc)
            runtime.verify(tape.payload, data, boxes, tape.ink)
            result.update(png=_save(files, name + ".png", data), boxes=boxes)
    return result


def _region(files, name, reading):
    tape = Carrier.make(lexicon(), reading.visual)
    result = _stream(files, name, tape, plate=reading.cuts is None)
    if reading.cuts is None:
        return result | dict(photo=False)
    if not isinstance(reading.original, Image.Image):
        raise ValueError("Photographic readout requires a decoded original")
    boxes = reading.cuts[:, :4].tolist()
    return result | dict(
        photo=True,
        png=_save(files, name + ".png", png(reading.original)),
        boxes=boxes,
        inserted=reading.cuts[:, 5].nonzero()[0].tolist(),
    )


def _map(files, search, number, frames):
    if f"map-{number}.png" in files:
        return
    (w, h), pic = search.paper.views[number]
    scaled = [
        (
            left * pic.width / w,
            t * pic.height / h,
            r * pic.width / w,
            b * pic.height / h,
        )
        for left, t, r, b in frames
    ]
    _save(files, f"map-{number}.png", png(runtime.overview(pic, scaled)))


def short(search, files, rank=1):
    """A quote has a witness interval. A learned answer-bank choice has none."""
    original = search.paper.index.sources[search.ranked[rank - 1].location]
    result = search.ask(rank).output
    raw, display = result.packets()
    if result.word is None:
        a, b = result.left, result.right
        if (
            not 0 <= a < b <= len(original.visual)
            or original.visual.cells[a:b] != display.ink.cells
        ):
            raise ArithmeticError("Answer differs from its printed span")
        if (
            original.cuts is not None
            and result.boxes != original.cuts[a:b, :4].tolist()
        ):
            raise ArithmeticError("Answer came from a different rectangle")
        if original.cuts is None and raw.ink != display.ink:
            raise ArithmeticError("A supplied glyph changed")
    elif result.boxes is not None or raw.ink != display.ink:
        raise ArithmeticError("A bank reply cannot be a quotation")
    return dict(
        rank=rank,
        source="learned" if result.word is not None else "quote",
        bank=result.word,
        start=result.left,
        end=result.right,
        boxes=result.boxes,
        probability=result.probability,
        mass_bank=result.bank_mass,
        original=_stream(files, "original", raw, plate=True),
        proposed=_stream(files, "answer", display, plate=True),
    )


def pack(search, *, answer=False, count=5):
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 5:
        raise ValueError("Offer between one and five results")
    files = {}
    papers = search.paper
    question = _region(files, "question", search.question)
    hits = []
    for i, address in enumerate(search.summary(count), 1):
        hit = search.ranked[i - 1]
        view = papers.index.sources[hit.location]
        data = _region(files, f"result-{i}", view)
        if address["page"] is not None:
            number = address["page"]
            _map(
                files,
                search,
                number,
                [x["rectangle"] for x in search.summary(count) if x["page"] == number],
            )
        hits.append(address | dict(rank=i, reading=data))
    output = dict(
        format="EquiSymbol/Article/1",
        model=MATCH if search.method == "match" else None,
        reader=ROOT,
        method=search.method,
        document=papers.meta,
        candidates=len(search.ranked),
        question=question,
        hits=hits,
        reply=None,
    )
    if answer:
        try:
            output["reply"] = short(search, files)
        except ValueError:
            output["answer_error"] = (
                "Could not read a short answer from the leading result."
            )
    output["hashes"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    return runtime.Envelope(output, files)


def arguments(argv=None):
    p = argparse.ArgumentParser(
        description="Rank visible passages on a local article with the learned Match index."
    )
    p.add_argument(
        "paper",
        type=Path,
        help="Local trusted PDF, photo, EQG strip, .md or .txt document",
    )
    p.add_argument(
        "questions", nargs="*", help="One or more typed questions about this paper"
    )
    p.add_argument(
        "--question-file",
        action="append",
        default=[],
        type=Path,
        help="A short pictured question, text file or EQG",
    )
    p.add_argument(
        "--question-ids",
        action="append",
        default=[],
        type=json.loads,
        help="JSON array of native content IDs",
    )
    p.add_argument(
        "--ids",
        action="store_true",
        help="Read the source file as a JSON array of native content IDs",
    )
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int)
    p.add_argument(
        "--answer", action="store_true", help="Include a tentative learned short answer"
    )
    p.add_argument(
        "--out", type=Path, required=True, help="New local directory for evidence"
    )
    a = p.parse_args(argv)
    if not 1 <= len(a.questions) + len(a.question_file) + len(a.question_ids) <= 128:
        p.error("Enter one to 128 questions")
    if a.out.exists():
        p.error("Choose an unused output directory")
    return a


def _ids(a):
    if not isinstance(a, list):
        raise ValueError("Native IDs must be a JSON array")
    return a


def main(argv=None):
    import torch

    torch.set_num_threads(1)
    os.umask(0o077)
    a = arguments(argv)
    if a.ids:
        if a.paper.stat().st_size > 1 << 20:
            raise ValueError("Use a smaller native ID file")
        source = _ids(json.loads(a.paper.read_bytes()))
    else:
        source = load_file(a.paper)
    stamp = perf_counter()
    reader = Reader.load()
    restore = perf_counter()
    paper = reader.open(source, first=a.first, last=a.last)
    indexed = perf_counter()
    a.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    print(
        json.dumps(
            dict(
                **paper.meta,
                load_seconds=restore - stamp,
                index_seconds=indexed - restore,
            )
        )
    )

    def inputs():
        yield from a.questions
        for path in a.question_file:
            yield load_file(path)
        for row in a.question_ids:
            yield _ids(row)

    for i, question in enumerate(inputs(), 1):
        t = perf_counter()
        result = pack(paper.find(question), answer=a.answer)
        dest = a.out / f"q{i:03d}"
        result.save(dest)
        rec = result.record
        reply = rec.get("reply")
        print(
            json.dumps(
                dict(
                    output=str(dest),
                    seconds=perf_counter() - t,
                    passages=[
                        dict(page=q["page"], field=q["field"], rectangle=q["rectangle"])
                        for q in rec["hits"]
                    ],
                    short=reply["proposed"]["text"] if reply else None,
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
