"""Opaque image decisions first. No held target access or shared conversational state."""

from collections import Counter
import sys
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
from time import perf_counter
import numpy as np
import torch
from equisymbol import stream_camera as sc
from equisymbol.reading_chain import Links
from research.writing_hands import emit as hx
from . import study as s, fit
from .study import c

ZIP = "captures.zip"
LOG = "replies.jsonl.gz"
TOTAL = 3840
e = hx.e


def bindings(pin, doc):
    return [
        c.check(s.path("fit"), pin),
        s.R / "emit.py",
        s.R / "fit.py",
        *hx.bindings(doc["training"], doc["sheets"]),
    ]


def schedule(docs, table):
    for (arm, exchange, idx), request in hx.schedule(docs, table):
        if arm != "hands":
            continue
        yield (exchange, idx), request
        r, face, _, src, qs = request
        if face in hx.sheets.STYLES and not exchange:
            out = [hx.sheets.paint(q, "basic") for q in qs]
            yield (False, idx), (r, face, "stream", src, [a for a, b in out])


class Decisions(fit.camera.Camera):
    """Keep selected addresses and both exact coordinate costs in native order."""

    def analyze(self, path, axes, modes, stats):
        paths = super().analyze(path, axes, modes, stats)
        labels, fields = fit.camera.segments(path, axes)
        assert np.array_equal(paths["local"], labels)
        grid = (labels >= 96) & (labels != self.hole)
        rows = np.zeros((len(labels) + 1, 7), dtype="<i4")
        rows[-1, 0] = -1
        for col, name in enumerate(s.ARMS):
            ids = paths[name]
            assert len(ids) == len(labels) and np.array_equal(ids[~grid], labels[~grid])
            rows[:-1, col] = ids
            if col == 0 or not grid.any():
                continue
            ids0 = np.divmod(labels[grid] - 96, 64)
            ids1 = np.divmod(ids[grid] - 96, 64)
            assert np.all(ids[grid] >= 96) and np.all(ids[grid] != self.hole)
            ix = np.flatnonzero(grid)
            for k, mat in enumerate(fields):
                loss = mat[ix, ids0[k]] - mat[ix, ids1[k]]
                rows[ix, 1 + 2 * col + k] = np.rint(np.maximum(loss, 0.0) * 4096.0)
        self.trace.append(rows)
        return paths

    def capture(self, raw, add, stats):
        self.trace = []
        tic = perf_counter()
        try:
            blocks = next(self.variants([sc.photo(raw)], stats=stats))
            all_states = []
            for m in s.ARMS:
                if blocks[m].reason:
                    raise ValueError(blocks[m].reason)
                all_states.append(
                    sc.Observation.from_reading(
                        blocks[m].reading, register=self.register
                    )
                )
        except ValueError as exc:
            all_states = [str(exc)] * 3
        ref = all_states[0]
        if not isinstance(ref, str):
            assert all(
                x.boxes == ref.boxes
                and x.source == ref.source
                and x.inserted == ref.inserted
                for x in all_states
            )
        data = b"".join(row.tobytes() for row in self.trace)
        self.trace = []
        stats["wall_capture"] += perf_counter() - tic
        stats["pictures"] += 1
        return dict(zip(s.ARMS, all_states, strict=True)), add(data, True)


class Prepared:
    def __init__(self, reader, cache, mode):
        self.engine = reader
        self.cache = cache
        self.mode = mode

    def lookup(self, raw):
        if isinstance(raw, str):
            return raw
        choice = self.cache[raw][self.mode]
        if isinstance(choice, str):
            raise ValueError(choice)
        return choice

    def open(self, raw):
        self.session = self.engine.open(self.lookup(raw))
        return self

    def ask(self, raw):
        return self.session.ask(self.lookup(raw))

    @property
    def last_picture(self):
        return self.session.last_picture


def restore(prior):
    eye = fit.app.camera(prior["optics"])
    reader = sc.Reader.load(sensor=eye)
    weights = Links.load(s.W / fit.TABLE, prior["files"][fit.TABLE], 8192)
    cam = Decisions(eye, weights)
    assert cam.hole == prior["literal"] and tuple(s.ARMS) == fit.camera.MODES
    return cam, reader


def main(pin):
    prior = s.read("fit", pin)
    cpu, _, record = s.anchor()
    t, b = s.begin("read", *bindings(pin, record))
    torch.set_num_threads(1)
    tic = perf_counter()
    cam, reader = restore(prior)
    assert cpu["base"] == e.source.p.ROOT
    seconds = perf_counter() - tic
    docs = e.records(s.hx.ROSTER)
    table = hx.sheets.read(s.hx.read("sheets", record["sheets"]), docs)
    names = set()
    counts, stats = Counter(), Counter()
    with ZipFile(s.W / ZIP, "x", allowZip64=True) as z:

        def add(raw, compact=False):
            key = c.digest(raw)
            if key not in names:
                z.writestr(
                    key, raw, compress_type=ZIP_DEFLATED if compact else ZIP_STORED
                )
                names.add(key)
            return key

        def responses():
            for index, ((swapped, idx), request) in enumerate(schedule(docs, table)):
                cache = {}
                traces = {}
                for raw in [request[3], *request[4]]:
                    if isinstance(raw, bytes) and raw not in cache:
                        cache[raw], traces[c.digest(raw)] = cam.capture(raw, add, stats)
                    else:
                        assert isinstance(raw, (bytes, str))
                assert len(traces) >= 1
                for k in range(3):
                    mode = s.ARMS[(index + k) % 3]
                    one = Prepared(reader, cache, mode)
                    trial = e.source.run_case(one, *request, add, lambda: None)
                    counts["sessions"] += 1
                    counts.update(ev["stop"] for ev in trial["events"])
                    yield dict(
                        trial, method=mode, displaced=swapped, read=idx, traces=traces
                    )
                if index % 32 == 31:
                    print(
                        index + 1,
                        dict(counts),
                        round(perf_counter() - tic, 2),
                        flush=True,
                    )
                    assert (s.W / ZIP).stat().st_size < 4 << 30

        ledger = c.rows(s.W / LOG, responses())
    assert counts["sessions"] == TOTAL
    assert counts["complete"] + counts["unavailable"] == TOTAL * 2
    s.finish(
        "read",
        t,
        b,
        training=pin,
        traffic=dict(counts),
        search=dict(stats),
        sheets=record["sheets"],
        load=seconds,
        blobs=len(names),
        model=cpu["base"],
        files={LOG: ledger, ZIP: c.sha(s.W / ZIP)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
