"""Ask a pictured question. Inspect the selected strip, page and complete writer output."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from radial.ilm.records import Media
from radial.stream_folio import Folio
from radial.stream_ink_sheet import CELLS, sheet, unpack

from .library import Dictionary, library, POINTER


def _dump(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n"


def _question(options, layer):
    if options.input is not None:
        path = options.input.resolve(strict=True)
        if not path.is_file() or path.stat().st_size > 1 << 20:
            raise ValueError("Use a JSON list of parts up to 1 MiB")
        return Media(layer, root=path.parent).field(json.loads(path.read_bytes())).blind()
    if options.question is not None:
        return layer.stream(options.question).blind()
    decoder = Media(layer)
    if options.image is not None:
        return layer.stream(decoder.file("image", options.image)).blind()
    return layer.stream(decoder.file("stream", options.question_stream)).blind()


def record(visit, answer, *, gap=None, pictures_only=False):
    ref = visit.reference
    out = dict(subject=ref.record(), page=None, answer=None)
    files = {"address.bin": ref.copy.packet}

    def ink(name, visual):
        parts = []
        for start in range(0, len(visual), CELLS):
            portion = Folio(visual.cells[start : start + CELLS])
            html = sheet(portion)
            if unpack(html) != portion:
                raise ValueError("Ink stream failed round trip")
            part = name + (f"-{len(parts)+1:03d}" if len(visual) > CELLS else "") + ".html"
            files[part] = html
            parts.append(part)
        return dict(cells=len(visual), visual=visual.fingerprint, streams=parts)

    ink("question", ref.question)
    ink("title", ref.title)
    if visit.entry is not None:
        out["page"] = dict(identity=visit.entry.identity, **ink("page", visit.entry.page))
    if answer is not None:
        prompt = visit.prompt(gap)
        out["prompt"] = ink("input", prompt)
        trace = dict(answer.trace)
        reading = trace.pop("reading", None)
        details = dict(
            **ink("answer", answer.visual),
            stop=answer.stop,
            origin=answer.origin,
            trace=trace,
            corrections=answer.corrections,
        )
        for item, cell in zip(answer.origin, answer.visual.cells, strict=True):
            if item["action"] == "lift" and (
                item["field"] != "question"
                or not 0 <= item["position"] < len(prompt)
                or prompt.cells[item["position"]] != cell
            ):
                raise ValueError("The ink differs from the cited input")
        if len(answer.visual):
            png = answer.png()
            if Folio.read(png) != answer.visual:
                raise ValueError("Answer PNG failed round trip")
            files["answer.png"] = png
        if "emission" in trace:
            from radial.ilm.second_ink import draft

            restored = draft(answer.visual, trace["emission"])
            details["draft"] = ink("draft", restored)
            files["draft-events.json"] = _dump(trace["emission"]["boundaries"]).encode()
        if "boundaries" in trace:
            files["events.json"] = _dump(trace["boundaries"]).encode()
        if not pictures_only:
            if reading is not None:
                details["reading"] = dict(
                    text=reading.project(minimum=0), cautious=reading.project(), **asdict(reading)
                )
            p = answer.projection
            details["projection"] = dict(
                cells=p.cells, text=p.text, holes=p.holes, native_ids=p.tokens()
            )
        out["answer"] = details
    out["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    return out, files


def run(options):
    import torch

    torch.set_num_threads(1)
    dst = options.output
    if dst.exists() or dst.is_symlink():
        raise FileExistsError("Use a new output directory")
    if not options.locate_only and not options.writer:
        raise ValueError("Use --writer DIRECTORY or --locate-only")
    if (options.emission is None) != (options.emission_sha256 is None) or (
        options.locate_only and options.emission is not None
    ):
        raise ValueError("--emission and --emission-sha256 require each other and the writer")
    if not 1 <= options.maximum <= 128:
        raise ValueError("Use a limit from one to 128 writer actions")
    collection = (
        Dictionary(options.dictionary)
        if options.dictionary is not None
        else nullcontext(options.collection)
    )
    with collection as pages:
        pipe = library(
            pages,
            folder=None if options.locate_only else options.writer,
            device=options.device,
            emission=(options.emission, options.emission_sha256)
            if options.emission is not None
            else None,
        )
        visit = pipe.visit(_question(options, pipe.model.input))
    answer = None
    if visit.entry is not None and not options.locate_only:
        answer = visit.write(pipe.model, maximum=options.maximum, project=not options.pictures_only)
    out, files = record(
        visit, answer, gap=pipe.model.stream("\n\n").visual, pictures_only=options.pictures_only
    )
    out.update(
        status="absent" if visit.entry is None else "located" if answer is None else "generated",
        pointer=POINTER,
        index="dictionary" if options.dictionary is not None else "collection",
        maximum=options.maximum if answer is not None else None,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        for name, content in files.items():
            (Path(tmp) / name).write_bytes(content)
        (Path(tmp) / "result.json").write_text(_dump(out), encoding="utf8")
        Path(tmp).rename(dst)
    return out


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--question")
    q.add_argument("--question-stream", type=Path)
    q.add_argument("--image", type=Path)
    q.add_argument("--input", type=Path, help="JSON question made of text, tokens or image parts")
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--dictionary", type=Path, help="Directory with fit.db and fit.bits")
    sources.add_argument("--collection", type=Path, help="User-supplied JSON list of titles and pages")
    p.add_argument("--locate-only", action="store_true", help="Stop after a single lookup")
    p.add_argument("--writer", type=Path, help="Visual writer folder with feedback projection")
    p.add_argument("--pictures-only", action="store_true")
    p.add_argument("--emission", type=Path, help="Optional single-cell emission weights")
    p.add_argument("--emission-sha256", help="Independent SHA-256 of the emission weights")
    p.add_argument("--device", default="cpu")
    p.add_argument("--maximum", type=int, default=128)
    p.add_argument("--output", required=True, type=Path)
    return p


def main():
    p = parser()
    try:
        o = p.parse_args()
        r = run(o)
    except (ValueError, OSError, IndexError, LookupError) as error:
        p.error(str(error))
    summary = dict(status=r["status"], output=str(o.output), subject=r["subject"], page=r["page"])
    if r["answer"]:
        a = r["answer"]
        summary.update(cells=a["cells"], stop=a["stop"], visual=a["visual"])
        if "reading" in a:
            summary.update(reading=a["reading"]["cautious"])
    print(_dump(summary), end="")


if __name__ == "__main__":
    main()
