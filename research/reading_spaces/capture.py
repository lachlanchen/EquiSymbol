"""Run the same frozen image camera once and preserve each placement of spaces."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import torch
from safetensors.torch import load_file
from equisymbol.letter_parts import camera, desk, marks
from equisymbol.paired_stream import PairedStrip
from equisymbol.reading_spaces import gap, vision
from research.letter_parts import capture as first, study as old, print_pages as pub
from . import study as s, learn
from .study import c

PACKETS = first.PACKETS
READINGS = first.READINGS
TRACES = first.TRACES
PREVIOUS = "earlier.gz"
BOTH = vision.MODES


def restore(fit):
    net = desk.sensor().sensor.net
    model = gap.Spaces()
    model.load_state_dict(load_file(str(s.file(fit, learn.WEIGHT))))
    model.eval().requires_grad_(False)
    rules = gap.Rules(model, fit["peak"]["limit"], fit["gaps"]["limit"])
    return vision.Sensor(net, rules)


def verify_earlier(row, old_row):
    assert row["source"] == old_row["source"] and row["packet"] == old_row["packet"]
    assert row["labels"] == old_row["labels"]
    if not row["packet"]:
        return
    trail = old_row["trail"]
    expect = row["trail"]
    assert list(map(lambda cut: tuple(cut) if cut else None, trail["cuts"])) == list(
        expect["cuts"]
    )
    assert [list(v) for v in expect["regions"]] == trail["regions"]
    for now, then in zip(expect["frames"], trail["frames"], strict=True):
        assert [list(x) for x in now["decisions"]] == then["decisions"]


def convert(reader, bank, views, media, save, stats, previous=None):
    for i, v in enumerate(views):
        batch = {}
        for kind in pub.FIELDS:
            key = v[kind]
            raw = pub.contents(media, key, "png")
            try:
                shots = reader.all(raw)
            except camera.Unreadable:
                shots = {k: None for k in BOTH}
            for name, img in shots.items():
                ctr = stats[name]
                trace = packet = labels = None
                ctr["fields"] += 1
                if img is not None:
                    data = img.stream.eqr
                    assert PairedStrip.loads(data) == img.stream
                    packet = save(data)
                    trace = img.metadata()
                    labels = bank.show(img.stream.reading.cells)
                    assert len(labels) == len(img.cuts)
                    ctr.update(
                        lines=len(img.regions),
                        marks=len(labels),
                        placed=sum(cut is not None for cut in img.cuts),
                        eligible=sum(w["eligible"] for w in img.paths),
                        added=sum(w["added"] for w in img.paths),
                    )
                else:
                    ctr["missing"] += 1
                record = dict(
                    mode=name,
                    rank=v["rank"],
                    face=v["face"],
                    lang=v["lang"],
                    kind=kind,
                    source=key,
                    packet=packet,
                    trail=trace,
                    labels=labels,
                    error="unreadable" if img is None else None,
                )
                if previous is not None and name == "parts":
                    verify_earlier(record, previous.pop((v["rank"], v["face"], kind)))
                batch[name, kind] = record
        for name in BOTH:
            for kind in pub.FIELDS:
                yield batch[name, kind]
        if (i + 1) % 80 == 0:
            print("fields", i + 1, stats["gaps"]["added"], flush=True)


def main(pop_pin, fit_pin):
    t, b = s.begin(
        "capture",
        s.R / "capture.py",
        s.R / "learn.py",
        s.E / "vision.py",
        *first.bindings(),
        c.check(s.path("print"), pop_pin),
        c.check(s.path("fit"), fit_pin),
    )
    torch.set_num_threads(1)
    doc = s.read("print", pop_pin)
    pop = s.read("population", doc["population"])
    fit = s.read("fit", fit_pin)
    assert fit["check"] == pop["check"]
    prior, _ = learn.previous(fit["check"])
    captures = old.read("capture", prior["capture"])
    pictures = old.read("print", captures["print"])
    assert pictures["population"] == pop["old"]
    start = perf_counter()
    reader = restore(fit)
    bank = marks.palette()
    earlier = {
        (r["rank"], r["face"], r["kind"]): r
        for r in old.rows(captures, TRACES)
        if r["mode"] == "parts"
    }
    assert len(earlier) == 1536
    previous = {m: Counter() for m in BOTH}
    begin = perf_counter()
    with ZipFile(old.file(pictures, pub.PIXELS)) as z:

        def diagnostic():
            for rec in convert(
                reader,
                bank,
                old.rows(pictures, pub.ROSTER),
                z,
                c.digest,
                previous,
                earlier,
            ):
                yield {k: v for k, v in rec.items() if k != "trail"}

        files = {PREVIOUS: c.rows(s.W / PREVIOUS, diagnostic())}
    assert not earlier and previous["parts"]["fields"] == 1536
    print("old", previous, flush=True)
    stats = {m: Counter() for m in BOTH}
    read = []
    seen = set()
    requested = perf_counter()

    def run(f):
        with ZipFile(s.file(doc, pub.PIXELS)) as src, ZipFile(
            f, "w", compression=ZIP_DEFLATED, compresslevel=1
        ) as z:

            def save(payload):
                return pub.push(z, seen, payload, "eqr")

            def capture():
                fields = {}
                for rec in convert(
                    reader, bank, s.rows(doc, pub.ROSTER), src, save, stats
                ):
                    yield rec
                    fields[rec["kind"]] = rec["packet"]
                    if len(fields) == len(pub.FIELDS):
                        read.append(
                            dict(
                                mode=rec["mode"],
                                rank=rec["rank"],
                                face=rec["face"],
                                lang=rec["lang"],
                                **fields,
                            )
                        )
                        fields = {}
                assert fields == {}

            files[TRACES] = c.rows(s.W / TRACES, capture())
            assert len(read) == doc["views"] * len(BOTH)
            for row in s.rows(pop, pub.r.PAGES):
                fields = {}
                for k in pub.FIELDS:
                    packet = bank.typed(row[k]).eqr
                    assert PairedStrip.loads(packet).eqr == packet
                    fields[k] = save(packet)
                read.append(
                    dict(
                        mode="typed",
                        face="",
                        rank=row["rank"],
                        lang=row["lang"],
                        **fields,
                    )
                )

    files[PACKETS] = c.install(s.W / PACKETS, run)
    files[READINGS] = c.rows(s.W / READINGS, read)
    print("new", stats, flush=True)
    s.finish(
        "capture",
        t,
        b,
        fit=fit_pin,
        print=pop_pin,
        population=doc["population"],
        files=files,
        previous=prior["capture"],
        unique=len(seen),
        palette=bank.signature(),
        inputs=len(read),
        earlier=previous,
        new=stats,
        seconds=dict(
            init=begin - start, old=requested - begin, new=perf_counter() - requested
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
