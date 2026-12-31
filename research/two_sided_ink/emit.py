"""Reader trials use the immutable camera's original proposals, never earlier grades."""

from collections import Counter
from time import perf_counter
from zipfile import ZIP_STORED, ZIP_DEFLATED, ZipFile
import sys
import torch
import numpy as np
from equisymbol import stream_camera as sc, side_camera as lens
from research.reading_chain import emit as old
from research.story_layout import emit as stories
from . import study as s, course, train
from .study import c

ZIP = "answers.zip"
LOG = "sessions.jsonl.gz"
GROUPS = {"story": 226, "displaced": 226, "stream": 128, "en": 128, "zh": 128}
MODES = lens.MODES
SESSIONS = 2 * sum(GROUPS.values()) * len(MODES)


def dependencies():
    _, _, r = old.s.anchor()
    return [
        *old.bindings(s.GRAPH, r),
        *stories.bindings(stories.s.FROZEN, s.STORY),
        "research/story_layout/emit.py",
        "research/reading_chain/emit.py",
        "research/reading_chain/study.py",
        "research/story_layout/study.py",
    ]


def schedule(rebuild=False):
    _, _, r = old.s.anchor()
    old_docs = old.e.records(old.s.hx.ROSTER)
    masks = old.hx.sheets.read(old.s.hx.read("sheets", r["sheets"]), old_docs, rebuild)
    for (swapped, idx), draft in old.schedule(old_docs, masks):
        row, face, arm, _, _ = draft
        if swapped or (face in old.hx.sheets.STYLES and arm != "stream"):
            continue
        group = "stream" if arm == "stream" else row["key"][:2]
        yield group, False, idx, draft
    del masks
    docs, table = stories.pages(s.STORY, rebuild=rebuild)
    for i, row in enumerate(docs):
        for face in old.hx.sheets.STYLES:
            view = face + "_original"
            questions = [old.hx.sheets.paint(q, face)[0] for q in row["questions"]]
            for other, k in ((False, i), (True, row["donor"])):
                yield (
                    ("displaced" if other else "story"),
                    other,
                    k,
                    (row, view, "stream", table[k, view], questions),
                )


class Camera(lens.Camera):
    def analyze(self, path, axes, modes, stats):
        variants = super().analyze(path, axes, modes, stats)
        original, fields = lens.chain.segments(path, axes)
        grid = (original >= 96) & (original != self.hole)
        values = np.zeros((len(original) + 1, 9), dtype="<i4")
        values[-1, 0] = -1
        values[:-1, 0] = original
        for j, k in enumerate(MODES, 1):
            y = variants[k]
            assert np.array_equal(y[~grid], original[~grid])
            assert np.all(y[grid] >= 96) and np.all(y[grid] != self.hole)
            values[:-1, j] = y
            if grid.any():
                ix = np.flatnonzero(grid)
                coord = [v[grid] for v in fields]
                a, b = lens.deficits(coord, original[grid] - 96)
                u, v = divmod(y[grid] - 96, 64)
                values[ix, 4 + j] = a[np.arange(len(ix)), u] + b[np.arange(len(ix)), v]
        self.trace.append(values.tobytes())
        return variants

    def capture(self, blob, add, stats):
        self.trace = []
        tic = perf_counter()
        try:
            readings = next(self.variants([sc.photo(blob)], modes=MODES, stats=stats))
            problem = next(
                (block.reason for block in readings.values() if block.reason), None
            )
            if problem:
                raise ValueError(problem)
            values = {
                k: sc.Observation.from_reading(v.reading, register=self.register)
                for k, v in readings.items()
            }
            ref = values["forward"]
            assert all(
                x.boxes == ref.boxes
                and x.source == ref.source
                and x.inserted == ref.inserted
                for x in values.values()
            )
        except ValueError as error:
            values = {k: str(error) for k in MODES}
        stats["pictures"] += 1
        stats["wall_capture"] += perf_counter() - tic
        sha = add(b"".join(self.trace), True)
        self.trace = []
        return values, sha


def restore(prepared, first, last):
    data = s.read("course", prepared)
    with np.load(s.file(data, course.COUNTS), allow_pickle=False) as z:
        models = {"counts": lens.Counts(z["un"], z["bi"], data["hole"])}
    for k, pin in zip(s.NEW, (first, last), strict=True):
        report = s.read(k, pin)
        assert report["verified"] and report["course"] == prepared
        assert report["earlier"] == ([first] if k == "product" else [])
        models[k] = train.restored(k, report, data["hole"])
    graph = old.s.read("fit", s.GRAPH)
    eye = old.fit.app.camera(graph["optics"])
    links = old.Links.load(old.s.W / old.fit.TABLE, graph["files"][old.fit.TABLE], 8192)
    camera = Camera(eye, links, models, "dense")
    assert camera.hole == data["hole"] + 96 == graph["literal"]
    return camera


def records(camera, reader, add, stats, counts):
    start = perf_counter()
    for i, (group, other, where, draft) in enumerate(schedule()):
        cache = {}
        traces = {}
        for image in (draft[3], *draft[4]):
            if isinstance(image, bytes) and image not in cache:
                cache[image], traces[c.digest(image)] = camera.capture(
                    image, add, stats
                )
        assert traces
        for j in range(len(MODES)):
            mode = MODES[(i + j) % len(MODES)]
            live = old.Prepared(reader, cache, mode)
            entry = old.e.source.run_case(live, *draft, add, lambda: None)
            counts["sessions"] += 1
            counts.update(a["stop"] for a in entry["events"])
            yield dict(
                entry,
                method=mode,
                group=group,
                displaced=other,
                read=where,
                traces=traces,
            )
        if (i + 1) % 32 == 0:
            print(
                i + 1,
                group,
                counts["sessions"],
                round(perf_counter() - start, 2),
                flush=True,
            )
            assert (s.W / ZIP).stat().st_size < 6 << 30


@torch.inference_mode()
def main(prepared, first, last):
    t, b = s.begin(
        "read",
        *dependencies(),
        *[
            c.check(s.path(k), p)
            for k, p in zip(("course", *s.NEW), (prepared, first, last), strict=True)
        ],
    )
    torch.set_num_threads(1)
    tic = perf_counter()
    camera = restore(prepared, first, last)
    reader = sc.Reader.load(sensor=camera.camera, device="cpu", graphs=False)
    load = perf_counter() - tic
    names = set()
    stats = Counter()
    counts = Counter()
    tic = perf_counter()
    with ZipFile(s.W / ZIP, "x", compression=ZIP_STORED) as z:

        def add(payload, small=False):
            sha = c.digest(payload)
            if sha not in names:
                z.writestr(
                    sha, payload, compress_type=ZIP_DEFLATED if small else ZIP_STORED
                )
                names.add(sha)
            return sha

        digest = c.rows(s.W / LOG, records(camera, reader, add, stats, counts))
    elapsed = perf_counter() - tic
    assert (
        counts["sessions"] == SESSIONS
        and counts["complete"] + counts["unavailable"] == 2 * SESSIONS
    )
    s.finish(
        "read",
        t,
        b,
        course=prepared,
        dense=first,
        product=last,
        model=old.e.source.p.ROOT,
        load=load,
        blobs=len(names),
        traffic=dict(counts),
        search=dict(stats),
        seconds=elapsed,
        files={LOG: digest, ZIP: c.sha(s.W / ZIP)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
