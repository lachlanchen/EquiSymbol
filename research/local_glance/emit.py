"""Complete, uncued two-question sessions. No gold openings during reading."""

from collections import Counter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
from time import perf_counter
import sys

import cv2
import numpy as np
import torch
from equisymbol import stream_camera as sc
from research.two_sided_ink import emit as earlier
from . import study as s, fonts, print_faces
from .study import gl, c

ZIP = "marks.zip"
LOG = "sessions.jsonl.gz"
MODES = gl.MODES
GROUPS = {**earlier.GROUPS, "transfer": 226}
SESSIONS = 2 * sum(GROUPS.values()) * len(MODES)


def dependencies():
    return [
        s.R / "print_faces.py",
        s.R / "emit.py",
        s.R / "fonts.py",
        s.R / "fit.py",
        *earlier.dependencies(),
        s.prior.R / "emit.py",
        "research/story_layout/reserve.py",
        c.check(s.prior.path("check"), s.CHECK),
        c.check(s.prior.path("read"), s.OLD),
    ]


def schedule(fallback, rebuild=False):
    yield from earlier.schedule(rebuild)
    yield from print_faces.extra(s.prior.STORY, fallback)


def capture(cam, blob, put, stats):
    start = perf_counter()
    data = b""
    try:
        image = sc.photo(blob)
        field = cam.prepare(image, stats)
        heard = {k: field.read(cam.step, k, check=True) for k in MODES}
        positions = list(field.faces)
        targets = gl.rotate(positions)
        trace = np.full((len(field.codes), 5), -1, dtype="<i4")
        for j, k in enumerate(MODES):
            trace[:, j] = heard[k]
        for i, h in zip(positions, targets, strict=True):
            trace[i, 3:] = [h, len(field.seats[i].near)]
        data = trace.tobytes()
        stats["look_changes"] += int((trace[:, 1] != trace[:, 0]).sum())
        stats["shift_changes"] += int((trace[:, 2] != trace[:, 0]).sum())

        def make(x):
            return sc.Observation.from_reading(
                field.pack(image, cam.camera, x).reading, register=cam.register
            )

        views = {k: make(v) for k, v in heard.items()}
        ref = views["dense"]
        assert all(
            v.boxes == ref.boxes
            and v.source == ref.source
            and v.inserted == ref.inserted
            for v in views.values()
        )
    except ValueError as exc:
        stats["unavailable"] += 1
        views = {k: str(exc) for k in MODES}
    stats["pictures"] += 1
    stats["wall_s"] += perf_counter() - start
    return views, put(data, True)


def generate(cam, reader, put, stats, counts, fallback):
    tic = perf_counter()
    for i, (group, swapped, j, draft) in enumerate(schedule(fallback)):
        cache = {}
        traces = {}
        tally = stats.setdefault(group, Counter())
        for value in (draft[3], *draft[4]):
            if isinstance(value, bytes) and value not in cache:
                cache[value], traces[c.digest(value)] = capture(cam, value, put, tally)
        for turn in range(len(MODES)):
            key = MODES[(i + turn) % len(MODES)]
            app = earlier.old.Prepared(reader, cache, key)
            row = earlier.old.e.source.run_case(app, *draft, put, lambda: None)
            counts["sessions"] += 1
            counts.update(a["stop"] for a in row["events"])
            yield dict(
                row, method=key, group=group, displaced=swapped, read=j, traces=traces
            )
        if (i + 1) % 32 == 0:
            print(
                group,
                i + 1,
                counts["sessions"],
                round(perf_counter() - tic, 3),
                flush=True,
            )
            assert (s.W / ZIP).stat().st_size < 3 << 30


@torch.inference_mode()
def main(pin):
    t, b = s.start("read", *dependencies(), c.check(s.path("fit"), pin))
    licensed = fonts.sources()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start = perf_counter()
    cam = s.load(pin)
    reader = sc.Reader.load(sensor=cam.camera, device="cpu", graphs=False)
    loader = perf_counter() - start
    stats = {}
    fallback = {}
    counts = Counter()
    seen = set()
    start = perf_counter()
    with ZipFile(s.W / ZIP, "x", compression=ZIP_STORED) as z:

        def put(raw, compact=False):
            digest = c.digest(raw)
            if digest not in seen:
                z.writestr(
                    digest, raw, compress_type=ZIP_DEFLATED if compact else ZIP_STORED
                )
                seen.add(digest)
            return digest

        log = c.rows(s.W / LOG, generate(cam, reader, put, stats, counts, fallback))
    seconds = perf_counter() - start
    assert counts["sessions"] == SESSIONS
    assert counts["complete"] + counts["unavailable"] == 2 * SESSIONS
    assert fonts.sources() == licensed
    s.save(
        "read",
        t,
        b,
        fit=pin,
        step=cam.step,
        fonts=licensed,
        fallback=fallback,
        search=stats,
        traffic=counts,
        blobs=len(seen),
        model=earlier.old.e.source.p.ROOT,
        load=loader,
        seconds=seconds,
        files={LOG: log, ZIP: c.sha(s.W / ZIP)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
