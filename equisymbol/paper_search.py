"""The same local article reader for file requests, the browser and Python.

Only the raw page, inferred glyphs and numerical index survive from one
question to the next. Nothing from a previous answer affects ranking.
"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
from PIL import Image
from radial.stream_folio import Folio, Glyph, png
from . import paper_reader as p, paper_packets as pk
from . import line_alphabet, line_capture, printed_paper
from .document_eye import runtime

ROOT = Path(__file__).resolve().parents[1]
LINE = "190829e402143241ecbbecbf922ff097e11fd43d0afea74509e16fe04bb676b0"
ALPHABET = "f4893b686500bb53a5da63aa203b0af27a4c7dc48d2222430109b91dd33ba283"
ENGINE = ROOT / ".local/stream-v1/printed-lines/lines.safetensors"


def _read(query):
    if query.cuts is None or not isinstance(query.original, Image.Image):
        return query
    # The captured question and captured page come from the same model.
    return replace(query, original=query.visual, cuts=None)


class PrintedHit(p.Search):
    def ask(self, rank=1):
        clean = _read(self.question)
        return p.Search(self.paper, clean, self.ranked, self.method).ask(rank)


def bind(paper, question, method="match"):
    trial = paper.find(question, method=method)
    if trial.question.cuts is not None and not isinstance(trial, printed_paper.Search):
        trial = PrintedHit(trial.paper, trial.question, trial.ranked, trial.method)
    return trial


def collect(trial, *, answer=True, rank=1, writer=None):
    """Preserve the search order, logging which hit supplied the short answer."""
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 1 <= rank <= min(5, len(trial.ranked))
    ):
        raise ValueError("Pick an available region from one through five")
    if rank != 1 and not answer:
        raise ValueError("Select a reading before choosing an answer source")
    out = pk.pack(trial)
    record, files = out
    if answer:
        extra = {}
        try:
            record["reply"] = pk.short(trial, extra, rank)
        except ValueError:
            record["answer_error"] = "This result could not supply a short answer."
        else:
            files.update(extra)
    reply = record["reply"]
    hit = trial.ranked[rank - 1]
    i = hit.location
    src = trial.paper.index.sources[i]
    addr = trial.paper.addresses[i]
    if reply and reply.get("boxes") and src.cuts is not None:
        raw = src.original
        if not isinstance(raw, Image.Image):
            raise ArithmeticError("Original view lost")
        if any(v < 0 for rect in reply["boxes"] for v in rect):
            raise ArithmeticError("Bad quote")
        source = Folio(tuple(Glyph.from_image(raw.crop(box)) for box in reply["boxes"]))
        original = p.Carrier.receive(p.lexicon(), files["original.eqg"])
        if original.corrections or original.ink != source:
            raise ArithmeticError("Quote no longer corresponds to its pixels")
        files["evidence.png"] = png(
            runtime.overview(raw.convert("RGB"), reply["boxes"])
        )
        if addr.page is not None:
            size, _ = trial.paper.views[addr.page]
            left, top = addr.rectangle[:2]
            record["quote_on_page"] = dict(
                page=addr.page,
                size=list(size),
                boxes=[
                    [x + left, y + top, r + left, b + top]
                    for x, y, r, b in reply["boxes"]
                ],
            )
    for q, row in enumerate(record["hits"]):
        pos = row["page"]
        if pos is not None:
            (w, h), preview = trial.paper.views[pos]
            x, y, r, b = row["rectangle"]
            patch = (
                x * preview.width / w,
                y * preview.height / h,
                r * preview.width / w,
                b * preview.height / h,
            )
            files[f"position-{q+1}.png"] = png(runtime.overview(preview, [patch]))
    if writer is not None:
        if rank != 1:
            raise ValueError("The companion uses the five top results together")
        readings = [trial.paper.index.sources[e.location] for e in trial.ranked[:5]]
        aux = writer.ask(readings, trial.question)
        record["companion"] = aux.record
        files.update({"writer-" + k: data for k, data in aux.files.items()})
    record["hashes"] = {k: sha256(z).hexdigest() for k, z in files.items()}
    return out


class Engine:
    def __init__(self, reader):
        self.reader = reader

    @classmethod
    def load(cls, *, shared=None, device="cpu"):
        if line_alphabet.alphabet_sha() != ALPHABET:
            raise ValueError("Visual alphabet has changed")
        base = p.Reader.load() if shared is None else p.Reader.shared(shared)
        sensor = line_capture.Camera.load(ENGINE, LINE, device)
        return cls(printed_paper.Reader(base, sensor))

    def open(self, source, *, first=1, last=None):
        from .long_paper import open_volume

        if isinstance(source, Path):
            source = p.load_file(source)
        return Volume(open_volume(self.reader, source, first, last))


class Volume:
    def __init__(self, paper):
        self.paper = paper

    def ask(self, question, *, answer=True, rank=1, writer=None):
        return collect(
            bind(self.paper, question), answer=answer, rank=rank, writer=writer
        )


def main(argv=None):
    import torch

    torch.set_num_threads(1)
    os.umask(0o077)
    opts = pk.arguments(argv)
    if opts.ids:
        if opts.paper.stat().st_size > 1 << 20:
            raise ValueError("Use a smaller list of IDs")
        source = pk._ids(json.loads(opts.paper.read_bytes()))
    else:
        source = p.load_file(opts.paper)
    start = perf_counter()
    engine = Engine.load()
    restore = perf_counter()
    paper = engine.open(source, first=opts.first, last=opts.last)
    indexed = perf_counter()
    opts.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    print(
        json.dumps(
            dict(
                **paper.paper.meta,
                load_seconds=restore - start,
                index_seconds=indexed - restore,
            )
        ),
        flush=True,
    )

    def questions():
        yield from opts.questions
        for file in opts.question_file:
            yield p.load_file(file)
        for ids in opts.question_ids:
            yield pk._ids(ids)

    for i, q in enumerate(questions(), 1):
        tick = perf_counter()
        result = paper.ask(q, answer=opts.answer)
        target = opts.out / f"q{i:03d}"
        result.save(target)
        reply = result.record.get("reply")
        print(
            json.dumps(
                dict(
                    output=str(target),
                    seconds=perf_counter() - tick,
                    places=[
                        {k: h[k] for k in ("page", "field", "rectangle")}
                        for h in result.record["hits"]
                    ],
                    short=reply["proposed"]["text"] if reply else None,
                    origin=reply["source"] if reply else None,
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
