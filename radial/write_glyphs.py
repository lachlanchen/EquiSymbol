"""Ask with glyphs, receive a visual answer, optionally read its stamps."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from .stream_folio import Folio
from .stream_written_page import (
    Page,
    Writer,
    Fragment,
    FIELD,
    RELEASE,
    reenter,
    boundary,
    interpret,
    visual,
)
from .stream_ink_sheet import unpack
from .stream_selection_base import lexicon, asset, ROOT

ROOM = "808302224d63ffb831cd6736480e17386fb2a16e4219f71e75a48f35f9ef80c1"
BASE = "evidence/stream-v1/assistant/model.json"
LIBRARY = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"


def library(*, expand=False):
    # Only the public interactive product may open the expanded index.
    from .stream_release import sources
    from .stream_reading_room import ReadingRoom

    spec = json.loads(asset(ROOT, BASE, LIBRARY).read_bytes())
    original = sources(spec, ROOT)
    return ReadingRoom.extend(original, ROOT, ROOM) if expand else original


def title(answer, reading):
    if not answer.lookup or answer.stop != "eos":
        return None
    owners = answer.parts
    cut = sum(len(k.cells) for k in owners[: owners.index(FIELD)] if isinstance(k, Fragment))
    if None in reading.names:
        return None
    return ("".join(reading.names[:cut]), "".join(reading.names[cut:]))


def illustrated(question, source, joint):
    gap = joint.alphabet.spelling.render(b"\n\n")
    joined = Folio((*source.cells, *gap.cells, *question.cells))
    return Page.query(joined)


def media(q, reference, joint, illustrate=False):
    if illustrate and reference is not None:
        return illustrated(q, reference, joint)
    return Page.query(q, passage=reference)


def requested(query, answer, reading, question, joint, shelf, *, illustrate):
    fields = title(answer, reading)
    result = dict(fields=fields, index=shelf.identity)
    if fields is None:
        return None, None, dict(result, status="unreadable")
    record = shelf.lookup(*fields)
    if record is None:
        return None, None, dict(result, status="absent")
    info = dict(
        result,
        head=record.head,
        citations=record.citations(),
        record=sha256(record.text().encode()).hexdigest(),
    )
    if illustrate:
        from .stream_dialogue_binding import display

        item = display(joint, shelf, record)
        reference = item.surface.strip_labels()
        info.update(stages=item.captions, source_images=item.source_ids)
        context = (
            illustrated(question, reference, joint)
            if len(question) + len(reference) + 6 <= 4096
            else None
        )
    else:
        reference = joint.alphabet.spelling.render(record.text().encode()).strip_labels()
        context = (
            query.add(answer, reference)
            if len(query.positions) + len(answer.positions()) + len(reference) + 4 <= 4096
            else None
        )
    return context, reference, dict(info, status="found" if context else "too_long")


def read(path, limit=64 << 20):
    if not path or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError("Use a nonempty, bounded input file")
    return path.read_bytes()


def stream(blob, joint):
    if blob.startswith(b"<"):
        return unpack(blob).strip_labels()
    from .stream_exchange import loads

    if joint is None:
        raise ValueError("Use a picture-only HTML stream or a file ending in .eqg")
    return joint.read(loads(blob, joint)).cells.strip_labels()


def inspect_input(attr, a, joint, scan):
    def opt(k):
        return getattr(a, attr + k)

    get = opt("text")
    if get is not None:
        if not 1 <= len(get) <= 4096:
            raise ValueError("Shorten the typed input")
        raw = get.encode()
        q = joint.alphabet.spelling.render(raw).strip_labels()
        return q, dict(kind="typed", source=sha256(raw).hexdigest())
    if opt("stream"):
        raw = read(opt("stream"))
        return stream(raw, joint), dict(kind="stream", source=sha256(raw).hexdigest())
    if opt("frames"):
        paths = opt("frames")
        if not 0 < len(paths) <= 256 or sum(p.stat().st_size for p in paths) > 64 << 20:
            raise ValueError("Too many input images")
        blobs = [read(p) for p in paths]
        return Folio.join(blobs).strip_labels(), dict(
            kind="frames", sources=[sha256(x).hexdigest() for x in blobs]
        )
    if opt("scan"):
        from .read_glyphs import observe

        q = observe(scan, read(opt("scan"), 32 << 20))
        return q.visible.visual.strip_labels(), dict(
            q.details, origins=q.visible.origins, boxes=q.visible.boxes
        )
    return None, None


def answer_info(answer):
    return dict(
        end=answer.stop,
        glyphs=len(answer.cells),
        events=answer.trace(),
        lookup=answer.lookup,
        sha256=answer.cells.fingerprint,
    )


def run(a):
    from .read_glyphs import save

    if a.output.exists():
        raise FileExistsError("Use a new output directory")
    if a.boundaries and not a.prefix:
        raise ValueError("Boundary metadata requires a page")
    if a.library and (
        a.pictures_only
        or a.prefix
        or any(getattr(a, "source_" + k) for k in ("scan", "text", "stream", "frames"))
    ):
        raise ValueError(
            "A library visit requires a first, readable question with no supplied reference"
        )
    if not 0 <= a.minimum <= 1:
        raise ValueError("Use a probability threshold in [0,1]")
    began = perf_counter()
    # Pure PNG or HTML needs no vocabulary at all.
    needs = (
        not a.pictures_only
        or a.text is not None
        or a.source_text is not None
        or (a.illustrated and any((a.source_scan, a.source_stream, a.source_frames)))
        or any(p and p.suffix.lower() != ".html" for p in (a.stream, a.source_stream, a.prefix))
    )
    joint = lexicon()[1] if needs else None
    scan = None
    if a.scan or a.source_scan:
        from .stream_open_print import OpenPrint

        scan = OpenPrint.load(illustrated=a.illustrated)
    user, input_info = inspect_input("", a, joint, scan)
    supplied, source_info = inspect_input("source_", a, joint, scan)
    prefix = ()
    if a.prefix:
        prior = stream(read(a.prefix), joint)
        prefix = reenter(prior, json.loads(read(a.boundaries, 1 << 20)) if a.boundaries else None)
    page = media(user, supplied, joint, a.illustrated)
    net = Writer.load(a.release, device=a.device)
    opts = dict(
        prefix=prefix, maximum=a.limit, width=a.width, full=a.all_intervals, cache=not a.no_cache
    )
    prepared = perf_counter()
    response = net.write(page, **opts)
    duration = perf_counter() - prepared
    estimate = None
    reader = None
    visit = None
    first = None
    # The naming head is not restored until the first answer has terminated.
    if not a.pictures_only:
        reader = visual.Interpreter.load(net.spec["replay"], device=a.device)
        estimate = interpret(response, reader, known=joint.known)
    files = {}
    if a.library and response.lookup:
        shelf = library(expand=a.library == "room")
        try:
            following, source_info_folio, visit = requested(
                page, response, estimate, user, joint, shelf, illustrate=a.illustrated
            )
        finally:
            shelf.close()
        first = answer_info(response)
        save(joint, files, "request", response.cells, False)
        if following is not None:
            supplied = source_info_folio
            page = following
            at = perf_counter()
            response = net.write(following, **opts)
            duration += perf_counter() - at
            estimate = interpret(response, reader, known=joint.known)
    save(joint, files, "question", user, a.pictures_only)
    if supplied is not None:
        save(joint, files, "source", supplied, a.pictures_only)
    save(joint, files, "answer", response.cells, a.pictures_only)
    files["boundaries.json"] = (json.dumps(boundary(response.parts)) + "\n").encode()
    row = dict(
        release=a.release,
        weights=net.spec["selected"]["weights"],
        input=input_info,
        source=source_info,
        layout=page.roles,
        prior_events=len(prefix),
        request=first,
        library=visit,
        **answer_info(response),
        files={k: sha256(b).hexdigest() for k, b in files.items()},
        seconds=dict(prepare=prepared - began, write=duration),
    )
    if estimate is not None:
        row.update(view=asdict(estimate), minimum=a.minimum, text=estimate.project(minimum=a.minimum))
    files["answer.json"] = (
        json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output.parent) as temp:
        root = Path(temp)
        for k, b in files.items():
            (root / k).write_bytes(b)
        root.rename(a.output)
    return row


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for before in ("", "source-"):
        group = p.add_mutually_exclusive_group(required=not before)
        group.add_argument("--" + before + "text")
        group.add_argument("--" + before + "scan", type=Path)
        group.add_argument("--" + before + "frames", type=Path, nargs="+")
        group.add_argument("--" + before + "stream", type=Path)
    p.add_argument("--prefix", type=Path, help="Picture-only HTML or an EQG stream of earlier marks")
    p.add_argument(
        "--boundaries", type=Path, help="Retain original events and 16 by 16 raw stamp feedback"
    )
    p.add_argument(
        "--illustrated",
        action="store_true",
        help="Find figures in scans and join a supplied record with the question",
    )
    p.add_argument(
        "--library", choices=("fit", "room"), help="Follow one exact lookup generated by the model"
    )
    p.add_argument("--pictures-only", action="store_true", help="Omit the optional output interpreter")
    p.add_argument("--limit", type=int, default=128, help="Maximum new events, including stop")
    p.add_argument("--width", type=int, default=4096, help="Maximum new glyphs")
    p.add_argument(
        "--minimum", type=float, default=0.8, help="Minimum confidence for reading a new drawing"
    )
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--all-intervals", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--release", default=RELEASE)
    p.add_argument("--output", required=True, type=Path)
    return p


def main():
    a = options().parse_args()
    if not 1 <= a.threads <= 8:
        raise ValueError("Use one to eight CPU threads")
    torch.set_num_threads(a.threads)
    out = run(a)
    print(
        json.dumps(
            {k: out[k] for k in ("end", "lookup", "glyphs", "text", "seconds") if k in out},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
