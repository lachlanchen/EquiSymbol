"""Freeze observations of the two-typeface reader before scoring."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from time import perf_counter
from zipfile import ZipFile
import gzip
import json
import os
import resource
import sys

from radial import form_ink as ink
from radial.form_material import DATA, ROOT, BASE, read, sha
from radial.stream_folio import Folio
from radial.trace_print import PREP, PrintReader, FOLDER
from research.chronicle_requests import PRIVATE, RESERVE
from research.prepare_visual_faces import PLAN, PACK, BOUND, HTML, FIT, save
from research.chronicle_browser_parity import RESERVATION
from research.emit_form_selector import Cells, pack
from research.form_catalogues import batches, title

PRIVATE_DIR = DATA / "reader/faces/sealed"
FREEZE = FOLDER / "freeze.json"
MODES = ("raw", "lookup", "whole")
VIEWS = ("primary", "sans", "alternating", "subject")


def bindings():
    pre = json.loads(read(FOLDER / "preparation.json", PREP))
    read(FOLDER / "design.md", PLAN)
    read(ROOT / "docs/forms.html", HTML)
    read(ROOT / "models/chronicle/joint/fit.json", FIT)
    read(PACK, pre["sha256"])
    read(BASE / "reader/bindings.json", BOUND)
    for k, v in pre["code"].items():
        read(ROOT / k, v)
    return dict(
        preparation=PREP,
        plan=PLAN,
        page=HTML,
        model=FIT,
        questions=RESERVATION,
        software={
            k: sha((ROOT / k).read_bytes())
            for k in (
                "research/read_visual_faces.py",
                "research/form_catalogues.py",
                "research/emit_form_selector.py",
                "radial/trace_print.py",
                "radial/trace_forms.py",
                "radial/form_reader.py",
                "radial/form_order.py",
            )
        },
    )


def sources():
    res = json.loads(read(RESERVE, RESERVATION))
    inputs = json.loads(read(PRIVATE, res["source"]))
    cases = [x for x in inputs if x["split"] in ("absent", "page", "switch", "simplified")]
    assert len(cases) == len(set(t["id"] for t in cases)) == 6882
    return sorted(cases, key=lambda x: (len(x["question"]), x["id"]))


def views(cases):
    for view in VIEWS:
        for page in (True, False):
            yield (
                view,
                [
                    r
                    for r in cases
                    if (r["split"] == "page") == page
                    and (view == "primary" or r["split"] in ("page", "absent"))
                ],
            )


def present(r, view):
    # Only the last diagnostic view needs the location of the subject.
    def side(i):
        return int(
            view == "sans"
            or (view == "alternating" and not i % 2)
            or (view == "subject" and i == r["at"])
        )

    return Folio(tuple(title(ink.print_cell(c, side(i))) for i, c in enumerate(r["question"])))


def main(pin):
    import torch

    if not __debug__ or pin != PREP or FREEZE.exists():
        raise ValueError("Expected an authenticated first run")
    torch.set_num_threads(1)
    t0 = perf_counter()
    spec = bindings()
    cases = sources()
    v = PrintReader.load()
    t1 = perf_counter()
    counts = Counter()
    stats = Counter()
    clock = defaultdict(Counter)
    book = v.edition
    PRIVATE_DIR.mkdir(parents=True, exist_ok=False)
    target = PRIVATE_DIR / "predictions.jsonl.gz"
    pictures = PRIVATE_DIR / "cells.zip"

    @lru_cache(maxsize=32768)
    def art(h):
        return ink.addressed_picture(book.art(h))

    headers = tuple(title(x) for x in book.board.keys)

    def display(ans, q):
        first = q.cells[ans.position].anonymous()
        returned = ans.items(book.board)
        shapes = [first]
        if ans.row is not None:
            for i, png in zip(ans.addresses, returned, strict=True):
                shapes.append(headers[i])
                if png:
                    shapes.append(art(png))
        code = book.channel.encode(ans.position, ans.addresses)
        pos, order, errors = book.channel.decode(code, len(q))
        assert pos == ans.position and order == ans.addresses and not any(errors)
        return dict(
            position=pos,
            page=ans.row,
            slots=order,
            stop=ans.stop,
            shortcut=ans.shortcut,
            returned=returned,
            wire=code.hex(),
            cells=[storage.keep(g) for g in shapes],
        )

    with gzip.GzipFile(str(target), "xb", mtime=0) as log, ZipFile(pictures, "x") as z:
        storage = Cells(z)
        for view, rows in views(cases):
            for i, batch in enumerate(batches(rows)):
                start = perf_counter()
                originals = [present(r, view) for r in batch]
                records = [
                    dict(id=r["id"], view=view, question=q.fingerprint, answers={})
                    for r, q in zip(batch, originals, strict=True)
                ]
                clock[view]["render_s"] += perf_counter() - start
                for mode in MODES:
                    start = perf_counter()
                    # Only anonymous observations and method, never row metadata.
                    predictions = v.choose(originals, mode)
                    clock[view][mode] += perf_counter() - start
                    start = perf_counter()
                    for ans, q, row in zip(predictions, originals, records, strict=True):
                        row["answers"][mode] = display(ans, q)
                    clock[view]["deliver_s"] += perf_counter() - start
                for r, q, row in zip(batch, originals, records, strict=True):
                    pack(log, row)
                    counts[view] += 1
                    stats[view] += len(q)
                if i % 24 == 0:
                    print(view, counts[view], round(perf_counter() - t1, 3), flush=True)
    assert counts == dict(primary=6882, sans=3872, alternating=3872, subject=3872)
    assert bindings() == spec
    files = {p.name: sha(p.read_bytes()) for p in (target, pictures)}
    save(
        FREEZE,
        dict(
            bindings=spec,
            counts=counts,
            cells=stats,
            rows=sum(counts.values()),
            methods=MODES,
            files=files,
            unique_images=len(storage.received),
            seconds=clock,
            cpu=list(os.sched_getaffinity(0)),
            torch=torch.__version__,
            setup_s=t1 - t0,
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            total_s=perf_counter() - t0,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
