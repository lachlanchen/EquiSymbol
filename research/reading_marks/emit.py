"""Separate, single-question submissions using every original optical reading."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile
import torch
from equisymbol.reading_marks import selector, field
from research.marked_paragraphs import capture
from research.mixed_quotes import study as photo, read
from . import fit, course, study as s
from .study import c

LOG = "intervals.gz"
INK = "cuts.zip"
CODE = [
    *course.SOURCES,
    s.R / "fit.py",
    s.R / "emit.py",
    s.E / "selector.py",
    "tests/test_reading_marks_select.py",
    photo.R / "read.py",
    "research/marked_paragraphs/capture.py",
    c.check(photo.path("read"), s.PRINTS),
]


def paired(controls):
    a, b = (s.read(k, controls[k]) for k in course.MODES)
    for k in (
        "course",
        "parent",
        "initial",
        "inventory",
        "codes",
        "seed",
        "optimizer",
        "orders",
        "steps",
        "examples",
    ):
        assert a[k] == b[k]
    assert b["terminal"] != a["terminal"] and a["parent"] == s.PARENT
    return dict(words=a, mixed=b)


def start_models(trials):
    engine, source = course.materials()
    out = {}
    times = {}
    for name in s.LABELS:
        if name == "prior":
            f = course.old.file(source, course.reader.WEIGHTS)
            digest = source["terminal"]
        else:
            f = s.file(trials[name], fit.WEIGHTS[name])
            digest = trials[name]["terminal"]
        tick = perf_counter()
        net = fit.restore(f, source, digest)
        assert c.digest(net.book.codes.numpy().tobytes()) == trials["words"]["codes"]
        out[name] = selector.Reader(engine, net.cuda())
        torch.cuda.synchronize()
        times[name] = perf_counter() - tick
    return out, times


def ask(net, tape, query, z):
    if tape is None or query is None:
        return dict(status="unavailable")
    try:
        r = net.read(tape, query)
    except field.TooWide:
        return dict(status="overlength")
    return dict(
        status="answered",
        interval=dict(start=r.start, stop=r.stop),
        packet=capture.save(z, r.strip.eqr),
        text=r.text,
        margin=r.margin,
        log_mass=r.log_mass,
        unassigned=r.unassigned,
        runs=r.runs,
    )


def main(words, mixed):
    t, b = s.begin("emit", *CODE, *(s.path(k) for k in course.MODES), gpu=True)
    controls = dict(words=words, mixed=mixed)
    trials = paired(controls)
    camera = photo.read("read", s.PRINTS)
    records = list(photo.rows(camera, read.DATA))
    assert camera["total"] == len(records) == 676
    board = course.old.energy.energy()
    start = perf_counter()
    models, times = start_models(trials)
    loaded = perf_counter() - start
    rows = []
    seconds = Counter()
    conditions = {k: Counter() for k in s.LABELS}

    def generate(f):
        with ZipFile(f, "w") as z, ZipFile(photo.file(camera, read.PAGES)) as images:
            for i, item in enumerate(records):
                image = item.get("page")
                tape = capture.get(images, image) if image else None
                assert len(item["questions"]) == 2
                for j, ref in enumerate(item["questions"]):
                    query = capture.get(images, ref) if ref else None
                    arms = {}
                    # Rotate call order. Each call encodes only one question.
                    a = len(rows) % len(s.LABELS)
                    for label in s.LABELS[a:] + s.LABELS[:a]:
                        tick = perf_counter()
                        r = ask(models[label], tape, query, z)
                        seconds[label] += perf_counter() - tick
                        conditions[label][r["status"]] += 1
                        arms[label] = r
                    assert len(set(a["status"] for a in arms.values())) == 1
                    rows.append(
                        dict(
                            i=i,
                            j=j,
                            photo=item["photo"],
                            source=image,
                            question=ref,
                            width=(len(tape) + len(query)) if tape and query else None,
                            arms=arms,
                        )
                    )
                if (i + 1) % 50 == 0:
                    print(
                        "pages",
                        i + 1,
                        conditions["mixed"],
                        round(perf_counter() - start, 2),
                        flush=True,
                    )

    files = {INK: c.install(s.W / INK, generate)}
    assert len(rows) == 1352
    files[LOG] = c.rows(s.W / LOG, rows)
    for k, v in models.items():
        expected = trials[k]["terminal"] if k in trials else trials["words"]["initial"]
        assert course.reader.code(v.net) == expected
    s.finish(
        "emit",
        t,
        b,
        board=board,
        files=files,
        training=controls,
        source=s.PRINTS,
        pages=len(records),
        questions=len(rows),
        calls=len(rows) * len(s.LABELS),
        conditions=conditions,
        prepare_s=loaded,
        restore_s=times,
        query_s=seconds,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
