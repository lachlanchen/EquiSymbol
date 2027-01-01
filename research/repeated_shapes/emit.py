"""Process the original requests on the chosen camera, with shared cuts in every arm."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import cv2
import numpy as np
import torch

from equisymbol import repeated_shapes as rl
from research.ink_pressure import emit as parent
from . import reserve as data, study as s
from .study import c

source = parent.old.earlier.old.e.source
LOG = "answers.gz"
ZIP = "glyphs.zip"
TRIALS = ("intact", "other")


def bindings():
    return [
        *parent.bindings(),
        *data.files(),
        s.ph.R / "emit.py",
        s.R / "emit.py",
        "equisymbol/sign_matches.py",
        "equisymbol/repeated_shapes.py",
        "tests/test_repeated_shapes.py",
        "tests/test_shape_cohort.py",
        s.A / "kernel.json",
    ]


def selection(pin):
    cert = s.ph.read("check", pin)
    result = s.ph.read("result", cert["result"])
    assert cert["application"] == result["decision"]["pending_recount"]
    close = s.ph.read("freeze", result["freeze"])
    models = close["models"]
    prefix, weights = parent.selection(models["predict"])
    assert prefix == s.PREFIX and models == weights and close["population"] == s.PREFIX
    name = cert["application"] or "hands"
    return name, models[name]


def schedule(pop, rebuild=False):
    rows = data.inputs(pop)
    with ZipFile(s.file(pop, data.PICTURES)) as z:
        for r, face, pics in data.images(pop, rows, check=rebuild):
            view = face + "_original"
            swap = r["donor"]
            digest = rows[swap]["media"][face][0]
            other = z.read(digest)
            assert c.digest(other) == digest and other != pics[0]
            yield "intact", False, r["ordinal"], (r, view, "stream", pics[0], pics[1:])
            yield "other", True, swap, (r, view, "displaced", other, pics[1:])


class Rectangle:
    """Enumerate all possible centres with the original dense integer risks."""

    def __init__(self, fields):
        self.rows = {
            k: v
            for f in fields
            if not isinstance(f, str)
            for k, v in f.complete.items()
        }
        self.calls = self.marks = 0
        self.seconds = 0.0

    def __call__(self, votes):
        t = perf_counter()
        row = np.zeros(rl.gl.N, np.int64)
        for v in votes:
            price = self.rows[id(v)]
            assert price.min() == price[v.at - rl.gl.EXT] == 0
            assert 0 <= price.max() <= rl.CAP
            row += price
        keep = {int(x) + rl.gl.EXT for x in np.where(row == row.min())[0]}
        self.calls += 1
        self.marks += len(votes)
        self.seconds += perf_counter() - t
        return keep


def capture(sensor, raw):
    try:
        return rl.Sheet(sensor, raw, audit=True)
    except ValueError as exc:
        return str(exc)


def triple(boxes, put):
    page = boxes[0]
    order = rl.MODES
    assert order == s.SESSIONS
    reference = Rectangle(boxes)
    evidence = {}
    observations = []
    for j, sheet in enumerate(boxes):
        if isinstance(sheet, str):
            observations.append({m: sheet for m in order})
            continue
        prior = sheet is not page and not isinstance(page, str)
        views = {}
        for mode in order:
            try:
                record = sheet.render(
                    mode, evidence.get(mode) if prior else None, reference=reference
                )
            except ValueError as exc:
                if mode != "local":
                    raise
                views = {m: str(exc) for m in order}
                break
            views[mode] = record
            if j == 0:
                evidence[mode] = record.table
            else:
                assert record.table is not evidence.get(mode)
        observations.append(views)
    assert len(observations) == 3
    memo = {k: [] for k in order}
    for fields in observations:
        plain = fields["local"]
        if isinstance(plain, str):
            assert all(x == plain for x in fields.values())
            for k in order:
                memo[k].append(None)
            continue
        y = plain.observed
        for k, item in fields.items():
            z = item.observed
            assert (
                y.source == z.source and y.inserted == z.inserted and y.boxes == z.boxes
            )
            changed = sum(
                a != b for a, b in zip(z.visual.cells, y.visual.cells, strict=True)
            )
            memo[k].append(
                dict(
                    tape=source.encoded(z.visual, put),
                    boxes=put(np.asarray(z.boxes, "<i4").tobytes(), True),
                    changed=changed,
                    costs=item.counts,
                )
            )
            assert changed == item.counts["edits"]
    outputs = [
        {k: x if isinstance(x, str) else x.observed for k, x in v.items()}
        for v in observations
    ]
    return outputs, memo, reference


def answer(pop, reader, put, counters, timers):
    start = perf_counter()
    for i, (kind, shift, index, sample) in enumerate(schedule(pop)):
        raw = [sample[3], *sample[4]]
        assert len(set(raw)) == 3
        if kind == "intact":
            questions = raw[1:]
            qs = [capture(reader.sensor, k) for k in questions]
        assert raw[1:] == questions
        fields = [capture(reader.sensor, raw[0]), *qs]
        available = [
            x
            for x in (fields if kind == "intact" else fields[:1])
            if not isinstance(x, str)
        ]
        timers["sensor_s"] += sum(f.base for f in available)
        timers["keys_s"] += sum(f.lookup for f in available)
        cache, memo, full = triple(fields, put)
        timers["dense_s"] += full.seconds
        counters["dense_groups"] += full.calls
        counters["dense_observations"] += full.marks
        table = dict(zip(raw, cache, strict=True))
        for turn in range(3):
            key = s.SESSIONS[(i + turn) % 3]
            app = parent.old.earlier.old.Prepared(reader, table, key)
            row = source.run_case(app, *sample, put, lambda: None)
            counters["sessions"] += 1
            counters.update(a["stop"] for a in row["events"])
            timers[key + "_reply_s"] += row["seconds"]
            yield dict(
                row,
                method=key,
                fields=memo[key],
                group=kind,
                read=index,
                displaced=shift,
            )
        if not (i + 1) % 16:
            print(
                i + 1,
                counters["sessions"],
                round(perf_counter() - start, 2),
                flush=True,
            )
            assert (s.W / ZIP).stat().st_size < 1500 << 20


@torch.inference_mode()
def main(panel, check):
    t, b = s.begin(
        "read",
        *bindings(),
        c.check(s.path("population"), panel),
        c.check(s.ph.path("check"), check),
    )
    pop = s.read("population", panel)
    assert data.paper.material() == pop["fonts"]
    name, pin = selection(check)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    tic = perf_counter()
    reader = parent.system(name, pin)
    loader = perf_counter() - tic
    counter, clock = Counter(), Counter()
    blobs = set()
    tic = perf_counter()
    with ZipFile(s.W / ZIP, "x") as z:

        def put(raw, compact=False):
            key = c.digest(raw)
            if key not in blobs:
                z.writestr(
                    key, raw, compress_type=ZIP_DEFLATED if compact else ZIP_STORED
                )
                blobs.add(key)
            return key

        log = c.rows(s.W / LOG, answer(pop, reader, put, counter, clock))
    assert counter["sessions"] == pop["selected"] * 2 * 2 * 3
    assert counter["complete"] + counter["unavailable"] == counter["sessions"] * 2
    assert data.paper.material() == pop["fonts"]
    s.finish(
        "read",
        t,
        b,
        population=panel,
        selection=check,
        name=name,
        model=pin,
        reader=source.p.ROOT,
        network=reader.sensor.camera.release,
        strength=reader.sensor.step,
        files={LOG: log, ZIP: c.sha(s.W / ZIP)},
        traffic=counter,
        groups=clock,
        load=loader,
        seconds=perf_counter() - tic,
        blobs=len(blobs),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
