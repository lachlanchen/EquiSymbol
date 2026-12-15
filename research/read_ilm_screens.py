"""Measure dictionary decisions from ordinary PNG pockets of ink. All source pages precede lookup."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter
import subprocess
import sys

from equisymbol import relations
from equisymbol.library import Dictionary, library, DATABASE, TILES, HERE, POINTER
from equisymbol.optics import OpticalInput
from radial.ilm.tokens import lexicon
from radial.stream_deictic import LIMIT
from research import render_ilm_questions as data
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

DIR = Path(".local/stream-v1/ilm/collection")
ROWS = data.PRIVATE / "measurements.jsonl.gz"
SEAL = data.PUBLIC / "freeze.json"
CODE = (
    "research/read_ilm_screens.py",
    "equisymbol/optics.py",
    "equisymbol/library.py",
    "equisymbol/relations.py",
    "radial/ilm/paper.py",
    "radial/ilm/language.py",
    "radial/ilm/compact_lookup.py",
    "radial/ilm/miniature.py",
    "radial/ilm/alphabet.py",
    "radial/ilm/impressions.py",
    "radial/ilm/library.py",
    "radial/ilm/quotation.py",
    "radial/ilm/tokens.py",
    "radial/stream_deictic.py",
    "radial/stream_shelf.py",
    "radial/stream_spot.py",
    "radial/stream_folio.py",
    "radial/stream_actions.py",
    "radial/stream_raster.py",
    "radial/stream_tape.py",
    "radial/stream_scroll_input.py",
    "radial/offline/camera.js",
    "radial/offline/columns.js",
    "radial/offline/frame.js",
    "docs/book.html",
)
MODES = ("phase", "rate")
ARMS = ("raw", "working")


def bindings(pin):
    if not __debug__ or not pin or sha(data.SEAL) != pin:
        raise ValueError("Need independently sealed pages")
    assert read(data.SEAL)["bindings"] == data.bindings()
    op, digest = relations.DEFAULT
    assert sha(op) == digest and sha(HERE / "subject.safetensors") == POINTER
    return dict(
        source=pin,
        study=data.ID,
        pointer=POINTER,
        optics=digest,
        database=DATABASE,
        pictures=TILES,
        program={f: sha(f) for f in CODE},
    )


@contextmanager
def track(times, name):
    t = perf_counter()
    try:
        yield
    finally:
        times[name] = perf_counter() - t


def observe(reader, exposure, raw, times):
    q = exposure.original if raw else exposure.working
    result = dict(ink=q.fingerprint)
    if len(q) > LIMIT:
        return dict(**result, status="too_long")
    arm = "raw" if raw else "working"
    with track(times, arm):
        visit = exposure.visit(reader, original=raw)
    ref = visit.reference
    orig = exposure.restore(ref)
    span = ref.address
    assert orig.visual.cells == exposure.original.cells[span.left : span.right]
    assert all(tuple(x["box"]) for x in orig.origin)
    result.update(
        status="found" if visit.entry else "missing",
        reference=ref.record(),
        original=orig.visual.fingerprint,
        boxes=[x["box"] for x in orig.origin],
        entry=visit.entry.identity if visit.entry else None,
        page=visit.entry.page.fingerprint if visit.entry else None,
        letters=[lexicon().known(g) for g in ref.title.cells],
    )
    return result


def inspect(lens, reader, mode, scene):
    times = {}
    try:
        with track(times, "stream"):
            tape = scene.stream(mode)
    except ValueError as e:
        if str(e) != "No glyphs detected":
            raise
        return dict(status="empty", times=times)
    with track(times, "match"):
        e = lens.read(tape)
        assert e.original is tape
        assert len(e.working) == len(tape) and all(c is None for c in e.working.doc.readings)
    hits = e.alignment.hits
    out = dict(
        status="ok",
        count=len(tape),
        index=tape.doc.index,
        decisions=[asdict(h) if h is not None else None for h in hits],
        empty=sum(h is None for h in hits),
        tied=sum(h is not None and not h.gap for h in hits),
        times=times,
    )
    out.update(raw=observe(reader, e, True, times), working=observe(reader, e, False, times))
    return out


def page(lens, reader, png):
    times = {}
    try:
        with track(times, "scan"):
            scene = lens.layer.scan(png)
    except ValueError as e:
        if any(term in str(e).lower() for term in ("node", "camera", "timeout", "30 seconds", "api")):
            raise
        return dict(status="no_layout", error=str(e), times=times)
    return dict(
        status="ok",
        times=times,
        pixels=scene.pixels,
        bands=len(scene.bands),
        vertical=scene.vertical,
        tilt=scene.tilt,
        **{m: inspect(lens, reader, m, scene) for m in MODES},
    )


def stream(lens, reader, pin):
    for j, (meta, face, digest, png) in enumerate(data.sources(pin)):
        t = perf_counter()
        record = page(lens, reader, png)
        yield dict(**meta, face=face, src=digest, page=record, seconds=perf_counter() - t)
        if (j + 1) % 64 == 0:
            print("pages", j + 1, flush=True)


def stats(rows):
    counts = Counter()
    events = defaultdict(list)
    for r in rows:
        counts["pages"] += 1
        events["overall"].append(r["seconds"])
        p = r["page"]
        counts[p["status"]] += 1
        events["scan"].append(p["times"]["scan"])
        if p["status"] != "ok":
            continue
        for m in MODES:
            obs = p[m]
            counts[m + "_" + obs["status"]] += 1
            if obs["status"] != "ok":
                continue
            for k in ("count", "empty", "tied"):
                counts[m + "_cells_" + k] += obs[k]
            for k, v in obs["times"].items():
                events[m + "_" + k].append(v)
            for arm in ARMS:
                counts[m + "_" + arm + "_" + obs[arm]["status"]] += 1
    assert counts["pages"] == 2048
    return dict(
        counts=counts,
        seconds={k: dict(n=len(v), median=median(v), sum=sum(v)) for k, v in events.items()},
    )


def authenticated(pin):
    if not pin or sha(SEAL) != pin:
        raise ValueError("Expected an external output digest")
    meta = read(SEAL)
    assert meta["bindings"] == bindings(meta["bindings"]["source"])
    assert sha(data.ROLL) == read(data.SEAL)["archive"]
    yield from load_rows(ROWS, meta["rows"])


def main(pin):
    start = perf_counter()
    root = cpu()
    b = bindings(pin)
    assert not ROWS.exists() and not SEAL.exists()
    t = {}
    with track(t, "lens"):
        lens = OpticalInput()
    with track(t, "open"):
        pages = Dictionary(DIR)
        reader = library(pages, layer=lens.layer)
    with pages:
        raw = save_rows(ROWS, stream(lens, reader, pin))
    measured = stats(load_rows(ROWS, raw))
    assert b == bindings(pin)
    index = lens.index
    write(
        SEAL,
        dict(
            bindings=b,
            rows=raw,
            reference=index.references[0].fingerprint,
            slots=len(index.slots),
            vector_bytes=index.vector_bytes,
            limit=LIMIT,
            restore=t,
            device="cpu",
            node=subprocess.check_output(["node", "--version"], text=True).strip(),
            **measured,
            cost=receipt(root, start),
        ),
    )
    print("sealed", sha(SEAL), read(SEAL)["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
