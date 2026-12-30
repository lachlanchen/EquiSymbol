"""One archive of the photographed and typed pages. Never import the answer loader."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import numpy as np
import torch

from research.two_questions import reserve as data
from research.stream_camera import emit as source

from . import study as s, audit
from .study import c

VIEW = data.FACES
NAMES = data.NAMES
SYSTEMS = s.ARMS + ("region",)
ZIP = "applications.zip"
LOG = "applications.jsonl.gz"
CHOICES = ("paired_capture", "visual_grid", "paired_type", *source.SOURCES)
MEASURE = "9f08df6522360920697431e1fc598153da3d63d489e178297ce1b3fd988c6dff"


def bindings(pin, roster):
    doc = s.read("restore", pin)
    return [
        *audit.files(doc["training"]["table"]),
        c.check(s.path("restore"), pin),
        c.check(data.s.path("source"), roster),
        data.s.R / "reserve.py",
        c.check(s.A / "measurement.md", MEASURE),
        s.R / "emit.py",
        source.s.R / "emit.py",
        *source.delivery.release(),
        c.check(source.ROOT / "reader.json", source.p.ROOT),
        *("equisymbol/" + name + ".py" for name in CHOICES),
        "radial/stream_folio.py",
    ]


def clean(text):
    return "".join(" " if t.isspace() else t for t in text)


def records(roster):
    doc = data.s.read("source", roster)
    rows = data.sources(doc)
    earlier, photos, partners = data.pages()
    assert doc["documents"] == len(rows) == 256
    for i, r in enumerate(rows):
        assert (r["id"], r["media"], r["ordinal"], r["donor"]) == (
            earlier[i]["id"],
            photos[i],
            i,
            partners[i],
        )
        assert all(r[k] == v for k, v in earlier[i].items())
    return rows


def requests(rows):
    for r in rows:
        yield (
            ("clean", False, r["ordinal"]),
            (
                r,
                "digital",
                "clean",
                clean(r["passage"]),
                list(map(clean, r["questions"])),
            ),
        )
    with ZipFile(data.RAW) as pictures:
        for j, face in enumerate(VIEW):
            for i, r in enumerate(rows):
                for displaced in (False, True):
                    read = r["donor"] if displaced else i
                    code = rows[read]["media"][face]
                    page = pictures.read(code)
                    assert c.digest(page) == code
                    for arm in range(len(SYSTEMS)):
                        method = SYSTEMS[(arm + i + j + int(displaced)) % len(SYSTEMS)]
                        role = "region" if method == "region" else "typed"
                        yield (
                            (method, displaced, read),
                            (r, face, role, page, list(map(clean, r["questions"]))),
                        )


def restored(releases, device, graphs):
    shared = source.model.Reader.load(
        sha256=source.p.ROOT, root=source.ROOT, device=device, graphs=graphs
    )
    readers = {"region": shared, "clean": shared}
    for arm, release in releases.items():
        sensor = audit.load(release, device)
        readers[arm] = source.visual.Reader.load(
            device=device, shared=shared, sensor=sensor
        )
        assert readers[arm].base is shared
    return readers


def measure(readers, docs, sync):
    """Same 64 original images, no inference batching across photos."""
    picks = [item for key in NAMES for item in [r for r in docs if r["key"] == key][:8]]
    with ZipFile(data.RAW) as media:
        images = [media.read(r["media"][face]) for r in picks for face in VIEW]
    assert len(images) == 64
    reports = {arm: [] for arm in s.ARMS}
    for i in range(6):
        for arm in s.ARMS[:: (-1 if i % 2 else 1)]:
            times = []
            failed = []
            markers = []
            for j, raw in enumerate(images):
                sync()
                tic = perf_counter()
                try:
                    stream = readers[arm].read(raw)
                except ValueError:
                    failed.append(j)
                    stream = None
                sync()
                times.append(perf_counter() - tic)
                markers.append(None if stream is None else len(stream))
            reports[arm].append(
                dict(times=times, wall=sum(times), marks=markers, failed=failed)
            )
    stats = {}
    for arm, runs in reports.items():
        assert all(row["marks"] == runs[0]["marks"] for row in runs)
        stats[arm] = dict(
            passes=[r["wall"] for r in runs[1:]],
            median=float(np.median([r["wall"] for r in runs[1:]])),
            failed=len(runs[0]["failed"]),
            images=len(images),
            warmup=runs[0]["wall"],
            per_image=float(np.median([t for r in runs[1:] for t in r["times"]])),
        )
    return dict(measurement=reports, inputs=list(map(c.digest, images))), stats


def main(pin, roster):
    t, b = s.begin("read", *bindings(pin, roster), gpu=True)
    torch.set_float32_matmul_precision("highest")
    snapshots = s.read("restore", pin)
    _, weights, _ = audit.claims(snapshots["training"]["table"])
    docs = records(roster)
    board = s.energy.energy()
    start = perf_counter()
    readers = restored(weights, "cuda:0", True)
    sync = torch.cuda.synchronize
    sync()
    load = perf_counter() - start
    timing, stats = measure(readers, docs, sync)
    ledger = "speed.json"
    files = {ledger: c.save(s.W / ledger, timing)}
    print("loaded", load, "timing", stats, flush=True)
    keys = set()
    counts = Counter()
    with ZipFile(s.W / ZIP, "x", allowZip64=True) as archive:

        def add(payload, compact=False):
            key = c.digest(payload)
            if key not in keys:
                archive.writestr(
                    key, payload, compress_type=ZIP_DEFLATED if compact else ZIP_STORED
                )
                keys.add(key)
            return key

        def collect():
            for i, (tag, req) in enumerate(requests(docs)):
                method, donor, read = tag
                out = source.run_case(readers[method], *req, add, sync)
                counts["sessions"] += 1
                counts.update(v["stop"] for v in out["events"])
                if (i + 1) % 64 == 0:
                    print(
                        "sessions",
                        i + 1,
                        dict(counts),
                        round(perf_counter() - start, 3),
                        flush=True,
                    )
                    assert (s.W / ZIP).stat().st_size < (7 << 30)
                yield out | dict(method=method, displaced=donor, read=read)

        files[LOG] = c.rows(s.W / LOG, collect())
    files[ZIP] = c.sha(s.W / ZIP)
    assert (
        counts["sessions"] == 256 * 13
        and sum(r.stat().st_size for r in s.W.glob("*")) < 13 << 30
    )
    s.finish(
        "read",
        t,
        b,
        board=board,
        files=files,
        blobs=len(keys),
        model=source.p.ROOT,
        training=pin,
        roster=roster,
        load=load,
        projection=stats,
        traffic=counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
