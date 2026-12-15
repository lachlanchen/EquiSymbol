"""Write and seal pictured outputs for both training objectives before grading."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import numpy as np
import torch

from radial import form_reader as reader
from radial.stream_folio import png
from radial.stream_shelf import file_hash
from research import (
    fit_form_selector as fit,
    form_catalogues as catalog,
    chronicle_requests as corpus,
    chronicle_sources as sources,
)

MEASURE = "9e41d8553d84c2b0d05af73ea9b1afcc57dd9ce2bc6335b5035fcf3c9bae76d9"
OUT = corpus.HERE / "deliveries"
FREEZE = corpus.PUBLIC / "freeze.json"


class Cells:
    def __init__(self, z):
        self.archive = z
        self.received = {}

    def keep(self, glyph):
        key = glyph.digest
        if key not in self.received:
            data = png(glyph.original())
            self.received[key] = sources.sha(data)
            self.archive.writestr(ZipInfo(key + ".png"), data)
        return key


def pack(file, row):
    file.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n")


def output(board, stream, answer, images, cache):
    visual = answer.return_stream(board, stream, images.bytes)
    pixels = [cache.keep(g) for g in visual.cells]
    return dict(
        position=answer.position,
        page=answer.row,
        slots=answer.addresses,
        stop=answer.stop,
        shortcut=answer.shortcut,
        returned=answer.items(board),
        cells=pixels,
    )


def sensor(board, case, view, books):
    if view != "payload":
        return board, None
    replacement = books.change(case)
    if replacement is None:
        return board, None
    r, t, u, image = replacement
    return board.replace(r, t, image), (r, t, u, image)


def collect(common, books, cases, old, face, view, models, cache, true, diagnostics, inventory, times):
    key = face + "/" + view + "/" + ("archive" if old else "commons")
    sequence = catalog.PERMUTATIONS["rotate" if view == "rotate" else "original"]
    relative = tuple(sequence.index(j) for j in range(6))
    inventory[key] += 0
    for batch in catalog.batches(cases):
        t = perf_counter()
        photos, queries = zip(*(catalog.pictured(v, face, view) for v in batch))
        inputs = [sensor(common, v, view, books) for v in batch]
        records = []
        for v, row, query, (board, donor) in zip(batch, photos, queries, inputs, strict=True):
            fixed = reader.baseline(board, row, relative)
            records.append(
                dict(
                    id=catalog.identifier(face, view, v),
                    view=view,
                    face=face,
                    question=query.fingerprint,
                    donor=donor,
                    fixed=output(board, query, fixed, books.images, cache),
                )
            )
        times["render_and_fixed"] += perf_counter() - t
        memory = {}
        for mode, model in models.items():
            t = perf_counter()
            p, opened, scores, z = model.select(common, photos)
            index, s = model.compose(common, opened, z)
            times[mode + "_network"] += perf_counter() - t
            memory[mode] = z
            t = perf_counter()
            for (board, _), v, query, j, address, ps, ys, r in zip(
                inputs, batch, queries, p, opened, scores, s, records, strict=True
            ):
                a = reader.readout(index, j, address, ys, check=True)
                b = reader.readout(index, j, address, ys, legal=False)
                r[mode] = dict(
                    legal=output(board, query, a, books.images, cache),
                    greedy=output(board, query, b, books.images, cache),
                    pointer=np.asarray(ps[: len(query)], "<f4").tobytes().hex(),
                    logits=np.asarray(ys, "<f4").tobytes().hex(),
                )
            times[mode + "_decode_and_write"] += perf_counter() - t
        for r in records:
            if view == "payload" and r["donor"] is None:
                continue
            pack(true, r)
            inventory[key] += 1
        # No heading supervision is passed to the above predictors. The diagnostic
        # receives a gold row only after both ordinary records have been written.
        if view == "original":
            t = perf_counter()
            extra = [dict(id=r["id"]) for r in records]
            oracle = [books.teacher(v) for v in batch]
            for mode, model in models.items():
                index, s = model.compose(common, oracle, memory[mode])
                for j, ys in enumerate(s):
                    extra[j][mode] = np.asarray(ys, "<f4").tobytes().hex()
            for r in extra:
                pack(diagnostics, r)
            times["privileged_diagnostic"] += perf_counter() - t


def close(pin):
    corpus.assert_hash(FREEZE, pin)
    receipt = sources.unpack(FREEZE)
    for f, v in receipt["bindings"].items():
        corpus.assert_hash(Path(f), v)
    for f, v in receipt["files"].items():
        corpus.assert_hash(OUT / f, v)
    return receipt


def run(a, b):
    t = perf_counter()
    if not __debug__ or torch.cuda.device_count() != 1:
        raise ValueError("Expected one GPU for both final states")
    corpus.assert_hash(corpus.PUBLIC / "delivery.md", MEASURE)
    if FREEZE.exists() or OUT.exists():
        raise FileExistsError("Existing collection")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.65)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fits = {}
    files = {}
    models = {}
    for mode, pin in zip(fit.MODES, (a, b), strict=True):
        path = fit.CHECKPOINT / mode
        files.update({str(path / "fit.json"): pin})
        models[mode] = reader.Reader(fit.restore(mode, pin), "cuda")
        fits[mode] = sources.unpack(path / "fit.json")
        files[str(path / "reader.safetensors")] = fits[mode]["reader"]
    for prop in ("initial", "examples", "files", "updates", "bindings", "seed"):
        assert fits["independent"][prop] == fits["joint"][prop]
    train = fit.data.inputs(fits["joint"]["bindings"])
    meta = corpus.held(train["reservation"])
    books = catalog.Books(meta)
    rows = sources.unpack(corpus.PRIVATE)
    files.update(
        {
            str(f): file_hash(f)
            for f in (
                Path(__file__),
                Path(fit.__file__),
                corpus.RESERVE,
                corpus.PUBLIC / "delivery.md",
                *catalog.file_paths(),
                fit.data.SEAL,
            )
        }
    )
    init = perf_counter() - t
    OUT.mkdir(parents=True)
    print("restore", init, len(rows), len(books.pages), len(books.earlier), flush=True)
    inventory = Counter()
    times = Counter()
    with ExitStack() as stack:
        channel = stack.enter_context(
            gzip.GzipFile(str(OUT / "responses.jsonl.gz"), "wb", compresslevel=3, mtime=0)
        )
        extra = stack.enter_context(
            gzip.GzipFile(str(OUT / "diagnostic.jsonl.gz"), "wb", compresslevel=3, mtime=0)
        )
        cells = Cells(stack.enter_context(ZipFile(OUT / "returned.zip", "x")))
        for face, view, old, cases in catalog.groups(books, rows, with_padding=True):
            board = books.page(old, face, view)
            collect(
                board, books, cases, old, face, view, models, cells, channel, extra, inventory, times
            )
            print(
                face,
                view,
                old,
                len(cases),
                round(perf_counter() - t, 2),
                len(cells.received),
                flush=True,
            )
    sources.save(OUT / "digests.json", cells.received)
    for f, sig in files.items():
        corpus.assert_hash(Path(f), sig)
    hashes = {p.name: file_hash(p) for p in sorted(OUT.iterdir())}
    assert torch.cuda.max_memory_allocated() <= 16 << 30
    receipt = dict(
        bindings=files,
        files=hashes,
        n=sum(inventory.values()),
        by_view=inventory,
        cell_count=len(cells.received),
        seconds=times,
        init=init,
        full_s=perf_counter() - t,
        gpu_peak=torch.cuda.max_memory_allocated(),
        device=torch.cuda.get_device_name(),
    )
    sources.save(FREEZE, receipt)
    print("sealed", receipt["n"], file_hash(FREEZE), receipt["full_s"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
