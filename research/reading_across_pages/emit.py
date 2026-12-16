"""Seal actual glyph streams, source rectangles and projected words before scoring."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import chain
import os
import struct
import sys
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from equisymbol.across_pages import AcrossPages
from equisymbol.bundle_evidence import Article, Bundle, Pictures
from equisymbol.context_reader import Reader
from equisymbol.visual_cache import identity
from equisymbol.continuation_camera import components
from equisymbol.evidence_pair import Selector
from equisymbol import evidence_runs
from research.reading_transfer import emit as prior
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import data, features, fit, paper

LAYERS = ("linked", "individual", "coverage", "all", "erased")
VIEWS = ("digital", "print")
FILES = (
    "research/reading_across_pages/emit.py",
    "equisymbol/across_pages.py",
    "equisymbol/bundle_evidence.py",
    "equisymbol/context_reader.py",
    "equisymbol/visual_language.py",
    "equisymbol/visual_features.py",
    "equisymbol/scan_intervals.py",
    "equisymbol/continuation_camera.py",
    "equisymbol/visual_cache.py",
    "equisymbol/glyph_projection.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_reading_pixels.py",
    "radial/stream_attention_transfer.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_scalar.py",
    "radial/stream_image_pointer.py",
    "radial/stream_pointer_vision.py",
    "research/reading_transfer/emit.py",
    "research/observe_stream_crop_learning.py",
    "research/stream_runtime.py",
)
OUT = data.PUB / "freeze.json"


def paths(view):
    if view not in VIEWS:
        raise ValueError(view)
    return (
        data.PUB / (view + ".json"),
        data.PRIVATE / (view + ".jsonl.gz"),
        data.PRIVATE / (view + ".zip"),
    )


def inputs(documents, archive, control, linked, transfer):
    if not all((documents, archive, control, linked, transfer)) or not __debug__:
        raise ValueError("Expected five external seals")
    sources = data.verify(documents, full=False)
    printing, layouts = paper.verify(archive)
    assert printing["binding"]["source"] == documents and len(layouts) == data.COUNT
    first = fit.verify("individual", control)
    second = fit.verify("linked", linked)
    assert second["control"] == control and first["binding"] == second["binding"]
    assert first["initial"] == second["initial"] and first["examples"] == sources["train"]["accepted"]
    assert all(
        i["order"] == j["order"] for i, j in zip(first["records"], second["records"], strict=True)
    )
    feat = first["binding"]["features"]
    assert sha(features.OUT) == feat and read(features.OUT)["binding"] == features.inputs(documents)
    prev = prior.closed(transfer)
    b = prev["bindings"]
    reader = prior.train.paths("interaction")[1] / "weights.safetensors"
    camera = prior.base.fit.paths("joint")[1]
    assert sha(reader) == b["fits"]["interaction"]["reader"] and sha(camera) == b["camera"]
    assets = [reader, camera, fit.target("linked")[1]]
    if b["reuse"]:
        assert sha(prior.cache.PATH) == b["table"]
        assets.append(prior.cache.PATH)
    return dict(
        pins=[documents, archive, control, linked, transfer],
        features=feat,
        reader=sha(reader),
        camera=sha(camera),
        table=b["table"] if b["reuse"] else None,
        backbone=b["common"],
        networks={r: sha(fit.target(r)[1]) for r in fit.ARMS},
        assets={p.name: p.stat().st_size for p in assets},
        controls=list(LAYERS),
        code={k: sha(k) for k in FILES},
    )


def restore(spec, device):
    path = prior.train.paths("interaction")[1] / "weights.safetensors"
    origin = Reader.load(path, arm="shared", checksum=spec["reader"], device=device)
    camera = (prior.base.fit.paths("joint")[1], spec["camera"])
    table = (prior.cache.PATH, spec["table"]) if spec["table"] else None
    reader, layer = components(origin, spec["backbone"], camera, table=table)
    if layer.eye.learning != "joint" or layer.eye.context != spec["reader"]:
        raise ValueError("The camera and reader do not share a visual basis")
    selected = {
        name: Selector.load(
            fit.target(name)[1], checksum=spec["networks"][name], mode=name, device=device
        )
        for name in fit.ARMS
    }
    selected.update(coverage=Selector(), all=None, erased=selected["linked"])
    readers = {key: AcrossPages(reader, layer, selected[key]) for key in LAYERS}
    parts = dict(eye=reader.eye, reader=reader.layer, camera=layer.eye.net, index=selected["linked"].net)

    def bytes_of(tensors):
        return sum(v.numel() * v.element_size() for v in tensors)

    sizes = {k: sum(v.numel() for v in m.parameters()) for k, m in parts.items()}
    params = tuple(chain.from_iterable(m.parameters() for m in parts.values()))
    buffers = tuple(chain.from_iterable(m.buffers() for m in parts.values()))
    assert len({x.untyped_storage().data_ptr() for x in params}) == len(params)
    assert all(not m.training for m in parts.values()) and not any(t.requires_grad for t in params)
    assert sizes == dict(eye=908352, reader=15468983, camera=671813, index=13025)
    return readers, dict(
        counts=sizes,
        parameters=sum(sizes.values()),
        weights=bytes_of(params),
        buffers=bytes_of(buffers),
        space=layer.eye.space.memory(),
        table=table is not None,
        table_storage=0 if table is None else bytes_of([reader.fixed.rows]),
    )


class Gallery:
    """Archive each distinct actual RGBA stream once with dimensions and order."""

    def __init__(self, archive):
        self.book = archive
        self.seen = set()

    def stamp(self, folio):
        if folio is None:
            return None
        if not 0 < len(folio) <= 96 or any(c != c.anonymous() for c in folio.cells):
            raise ValueError("Require a finite anonymous slice of the visual tape")
        data = struct.pack("<I", len(folio)) + b"".join(
            struct.pack("<II", c.width, c.height) + c.rgba for c in folio.cells
        )
        key = sha256(data).hexdigest()
        if key not in self.seen:
            self.book.writestr(key, data)
            self.seen.add(key)
        return key


def record(answer, sink, seconds):
    if answer.location is not None:
        a = answer.location
        assert a.stop - a.start == len(answer.visual) == len(answer.evidence) == len(answer.spelling)
        assert a.article in answer.chosen and answer.issue is None
    else:
        assert answer.issue and answer.visual is answer.evidence is answer.spelling is None
    return dict(
        chosen=list(answer.chosen),
        decision=asdict(answer.prediction) if answer.prediction else None,
        address=asdict(answer.location) if answer.location else None,
        text=answer.spelling,
        visual=sink.stamp(answer.visual),
        original=sink.stamp(answer.evidence),
        boxes=answer.boxes,
        issue=answer.issue,
        ns=seconds,
    )


def depict(layer, book, ids, images):
    # The question always uses the exact same unnamed input pictures.
    gallery = Pictures(book.cells[book.space])
    q = gallery.encode(book.cells[k] for k in ids)
    articles = tuple(Article.photograph(layer, gallery, p) for p in images)
    return Bundle(gallery, q, articles)


def article_record(pictures, p, definitions):
    item = dict(title=len(p.title), body=len(p.body), failure=p.failure)
    if definitions is not None and not p.failure:
        shapes = [pictures.cells[i] for i in p.joined(pictures.space)]
        assert len(p.boxes) == len(p.original) == len(shapes) - p.gap
        # Preserve every working shape even when there is no corresponding
        # entry in the registered alphabet. Unknown forms use the observed crop.
        slots = []
        for i, key in enumerate(chain(p.title, p.body)):
            ink = identity(pictures.cells[key])
            slot = definitions.get(ink)
            assert slot is not None or ink == identity(p.original[i])
            slots.append(slot)
        item.update(
            boxes=p.boxes, working=tape_hash(shapes), observed=tape_hash(p.original), slots=slots
        )
    return item


def tape_hash(cells):
    h = sha256()
    for g in cells:
        h.update(struct.pack("<II", g.width, g.height))
        h.update(g.rgba)
    return h.hexdigest()


def clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter_ns()


def one(row, q, pairs, book, readers, images, archive, definitions=None):
    layer = readers["linked"].layer
    device = readers["linked"].device
    begin = clock(device)
    bundle = (
        Bundle(book, q, tuple(Article(*pair) for pair in pairs))
        if images is None
        else depict(layer, book, q, images)
    )
    cost = clock(device) - begin
    assert len(bundle.articles) == len(pairs)
    # Rotate which arm precedes which. There is no reuse of a learned
    # decision, measurement of an unknown glyph or question attention state.
    sequence = np.roll(np.arange(len(LAYERS)), row["order"] % len(LAYERS))
    predictions = {}
    for j in sequence:
        arm = LAYERS[j]
        start = clock(device)
        choice = readers[arm].read(bundle, erased=arm == "erased")
        elapsed = clock(device) - start
        predictions[arm] = record(choice, archive, elapsed)
    return dict(
        id=row["id"],
        order=row["order"],
        source=row["source"],
        question=len(q),
        pages=[article_record(bundle.pictures, p, definitions) for p in bundle.articles],
        preparation_ns=cost,
        answers=predictions,
    )


def order(view, roster, priority):
    if view == "digital":
        for i, r in enumerate(roster):
            assert i == r["order"]
            yield r, None
    elif view == "print":
        for k, group in enumerate(priority):
            r = roster[group["order"]]
            assert (r["id"], r["source"], r["print_order"]) == (group["id"], group["source"], k)
            assert len(group["images"]) == len(r["fields"][1])
            yield r, group
    else:
        raise ValueError(view)


def generation(view, setup, readers, gallery):
    pages, targets, priority = setup
    definitions = None
    if view == "print":
        definitions = {identity(c): k for k, c in enumerate(readers["linked"].layer.eye.register)}
    started = perf_counter()
    with ZipFile(paper.PATH) as book:
        for i, (r, recording) in enumerate(order(view, targets, priority), 1):
            q, pairs = pages.fields(r)
            rasters = paper.pictures(book, recording) if recording else None
            yield one(r, q, pairs, pages, readers, rasters, gallery, definitions)
            if i % (250 if view == "digital" else 16) == 0:
                print("bundles", i, view, round(perf_counter() - started, 3), flush=True)


def summary(view, rows):
    count = 0
    errors = Counter()
    per_arm = {k: [] for k in LAYERS}
    windows = Counter()
    misses = Counter()
    common = 0
    for row in rows:
        count += 1
        assert row["preparation_ns"] > 0 and set(row["answers"]) == set(LAYERS)
        common += row["preparation_ns"]
        errors.update(p["failure"] or "ok" for p in row["pages"])
        for arm, answer in row["answers"].items():
            assert answer["ns"] > 0
            per_arm[arm].append(answer["ns"] + row["preparation_ns"])
            if answer["issue"] is not None:
                misses[arm] += 1
            else:
                windows[arm] += answer["address"]["windows"]
    assert count == (data.N_DEV if view == "digital" else data.COUNT)
    elapsed = {}
    for k, samples in per_arm.items():
        quantiles = np.percentile(samples, [50, 95]) / 1e6
        elapsed[k] = dict(
            seconds=sum(samples) / 1e9,
            median_ms=float(quantiles[0]),
            p95_ms=float(quantiles[1]),
            windows=windows[k],
            misses=misses[k],
        )
    return dict(
        queries=count,
        calls=count * len(LAYERS),
        pages=dict(errors),
        timing=elapsed,
        common_seconds=common / 1e9,
    )


def confirmed(view, pin, spec):
    out, ledger, ink = paths(view)
    if not pin or sha(out) != pin or not __debug__:
        raise ValueError("Require complete model outputs")
    result = read(out)
    assert result["view"] == view and result["binding"] == spec
    assert result["pixels"] == sha(ink) and result["rows"] == sha(ledger)
    assert result["summary"]["queries"] == (data.N_DEV if view == "digital" else data.COUNT)
    return result


def setup(spec):
    documents, archive = spec["pins"][:2]
    meta = data.verify(documents)
    printer, priority = paper.verify(archive)
    assert printer["binding"]["source"] == documents
    stock = data.Pictures(meta)
    book = Pictures.from_gray(stock.pixels, stock.space)
    assert book.space == stock.space and book.white == stock.white
    stock.cells = book.cells
    return stock, paper.requests(meta), priority


def run(view, *pins):
    first = perf_counter()
    os.umask(0o077)
    data.src.bounds(20, True)
    prior.base.numerical()
    spec = inputs(*pins)
    out, ledger, ink = paths(view)
    if any(k.exists() for k in (out, ledger, ink, OUT)):
        raise FileExistsError("Preserve initial article predictions")
    t = perf_counter()
    feed = setup(spec)
    preparation = perf_counter() - t
    _, stamp = evidence_runs.kernel()
    with job(0.74) as worker:
        assert worker.world == 1
        start = clock(worker.device)
        readers, sizes = restore(spec, worker.device)
        load = (clock(worker.device) - start) / 1e9
        print("visual reader", sizes, round(load, 2), flush=True)
        before = energy(worker.gpus)
        with ZipFile(ink, "x", compression=ZIP_DEFLATED, compresslevel=2) as tape:
            archive = Gallery(tape)
            with torch.inference_mode():
                fingerprint = save_rows(ledger, generation(view, feed, readers, archive))
        after = energy(worker.gpus)
        timing = summary(view, load_rows(ledger, fingerprint))
        assert len(archive.seen) > 0 and spec["code"] == {k: sha(k) for k in FILES}
        payload = sha(ink)
        cost = fit.train.original.guard(first)
        assert cost["wall_seconds"] < 5400
        write(
            out,
            dict(
                view=view,
                binding=spec,
                rows=fingerprint,
                pixels=payload,
                distinct=len(archive.seen),
                setup=preparation,
                load=load,
                inventory=sizes,
                comparison_kernel=stamp,
                summary=timing,
                cost=cost,
                energy=[before, after],
            ),
        )
    print("terminal", sha(out), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
