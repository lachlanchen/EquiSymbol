"""Carry two location readers and five context rules through one unchanged edition."""

from collections import Counter
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import cv2
import numpy as np
import torch

from equisymbol.visual_dialogue import (
    illustrated_reading as app,
    visible_subject as v,
    square_lines as q,
    gap_decision as g,
    ink,
)
from research.follow_ink import machine
from research.pictured_catalogue.emit import Store
from research.visible_subject import study as old, emit as earlier
from research.stream_runtime import job
from . import study as s, emit
from .study import c
from .train import weights, permutation, DATA

REGISTRATION = "0e2bb2f3f972f45bdbe4ac8e4ba6e68d6c7ea5df40f4d8bf1554d3d64168f99c"
POINT_FIT = "b9d4542bab5e879cc9c2e8dbce764c146e732c4ab34144ac2a0ab9cbfb37da06"
FOLDER = s.W / "transfer"
OLD = ("earlier", "fresh")
METHODS = q.POINTS + q.METHODS


def studies(pin):
    record, ra = s.load("recount", pin)
    assert record["passed"]
    r, b = s.load("result", record["result"])
    verified, h = s.load("verified", r["verified"])
    runs, both = s.load("emit", verified["emit"])
    match, data = s.load("train-data", verified["model"])
    enrollment, fs = s.load("enrol", verified["enrol"])
    previous, pp = old.load("sources", s.PREVIOUS)
    earlier_fit, pf = old.load("fit", POINT_FIT)
    if earlier_fit["source"] != s.PREVIOUS or match["enrol"] != verified["enrol"]:
        raise ValueError("Unreported data edition")
    protocol = c.check(s.A / "subject-method.md", REGISTRATION)
    old_net = c.check(c.BASE / "local-illustrations/networks.json", app.NETWORKS)
    b.update(ra | h | both | data | fs | pp | pf)
    b.update(
        s.bindings(
            protocol,
            s.P / "transfer.py",
            s.M / "square_lines.py",
            s.M / "illustrated_reading.py",
            s.M / "chronology.py",
            s.M / "subject.py",
            s.M / "visual_order.py",
            s.M / "order_paths.py",
            s.M / "visible_subject.py",
            s.M / "subject_patches.py",
            s.M / "volume.py",
            "equisymbol/visible_reply.py",
            old.R / "emit.py",
            "research/pictured_catalogue/emit.py",
            old_net,
            earlier.PREVIOUS,
        )
    )
    return b, runs, previous, enrollment, match


def panels(previous, enrollment):
    def fresh(file):
        return c.check(emit.ORIGINAL / file, enrollment["files"][file])

    yield ("earlier", *old.inputs(previous))
    stream = c.consume(fresh("source.jsonl.gz"), enrollment["files"]["source.jsonl.gz"])
    cases = list(stream)
    if len(cases) != enrollment["transfer"]["questions"] or len(
        {a["id"] for a in cases}
    ) != len(cases):
        raise ValueError("Question count")
    if any(
        set(z) != {"id", "rgb", "png"} or z["id"] != old.rank("photo/" + z["png"])
        for z in cases
    ):
        raise ValueError("Question fields")
    yield ("fresh", cases, fresh("questions.zip"))


def actors():
    point, caption, direction = app.optics(POINT_FIT, small=True)
    meta = c.read(earlier.PREVIOUS, earlier.PREVIOUS_SHA)
    prev = v.locator(
        v.subject.ROOT / "point.safetensors", meta["weights"], point.alphabet
    )
    return dict(coordinate=prev, change=point), caption, direction


def context(runs, training, d):
    palette = g.Palette.open(
        c.check(DATA / "atlas.npz", training["files"]["atlas.npz"])
    )
    net = g.Context(palette, d)
    which = {}
    for tag in g.ARMS[:2]:
        result, _ = s.load(tag, runs[tag])
        path = c.check(weights(tag), result["weights"])
        net.add(tag, path, permutation(tag))
        which[tag] = dict(parameters=result["parameters"], bytes=path.stat().st_size)
    with np.load(c.check(DATA / "markov.npz", training["files"]["markov.npz"])) as bank:
        net.counts(bank["un"], bank["bi"])
    return net, which


def stream_packet(folio, put):
    if folio is None or not len(folio):
        return None
    opaque = v.Carrier.make(v.lexicon(), folio)
    back = v.Carrier.receive(v.lexicon(), opaque.payload)
    if back.corrections or back.ink != folio:
        raise ValueError("Changed source ink")
    return put(opaque.payload)


def lookup(book, caption, reverse, name, put):
    title = v.title_stream(name)
    table, status = v.entry(book, title)
    trace = None
    if table is not None:
        snapshot = v.chronology.observe(caption, table)
        answer = v.chronology.write(table, snapshot, reverse)
        trace = answer.trace()
        if put(answer.packet.payload) != trace["payload"]:
            raise ArithmeticError("Writing mismatch")
    return dict(
        name=name,
        status=status,
        packet=put(title.payload) if title else None,
        reply=trace,
    )


def nominate(image, eye, readers, net, put):
    start = perf_counter()
    line = eye.read(image)
    slots = line.stream(image)
    optical = perf_counter()
    letters = stream_packet(slots, put)
    proposals = {}
    locations = {}
    for tag, detector in readers.items():
        point = detector.read(image)
        locations[tag] = point.record()
        proposals[tag] = dict(
            name=v.from_point(point).name,
            source=tag,
            site=None,
            box=locations[tag]["box"],
            packet=stream_packet(point.stream, put),
        )
    coord = perf_counter()
    if line.accepts:
        for tag, value in q.choose(line, net).items():
            selected = v.Folio((slots.cells[value["site"]],))
            proposals[tag] = value | dict(packet=stream_packet(selected, put))
    else:
        proposals.update({k: proposals["change"].copy() for k in q.METHODS})
    if set(proposals) != set(METHODS):
        raise ValueError("Decision roster")
    return (
        proposals,
        locations,
        line.record(),
        letters,
        dict(
            layout=optical - start,
            pointers=coord - optical,
            gaps=perf_counter() - coord,
        ),
    )


def picture(raw, rec):
    image = ink.photo(raw)
    if c.digest(raw) != rec["png"] or ink.visual_hash(image) != rec["rgb"]:
        raise ValueError("Photographic input changed")
    return image


@torch.no_grad()
def response(raw, source, eye, readers, net, put, book, caption, direction):
    begin = perf_counter()
    image = picture(raw, source)
    votes, where, line, marks, clock = nominate(image, eye, readers, net, put)
    query = direction.read(image)
    ready = perf_counter()
    names = list(dict.fromkeys(vote["name"] for vote in votes.values()))
    pages = [lookup(book, caption, query["reverse"], name, put) for name in names]
    end = perf_counter()
    return source | dict(
        arms=votes,
        points=where,
        line=line,
        slots=marks,
        direction=query,
        pages=pages,
        seconds=clock | dict(total=end - begin, lookup=end - ready),
    )


def panel_run(
    phase, folder, cases, photos, eye, readers, net, put, book, caption, direction
):
    start = perf_counter()
    stats = Counter()

    def produce(z):
        for i, source in enumerate(cases, 1):
            raw = z.read(source["png"] + ".png")
            r = response(raw, source, eye, readers, net, put, book, caption, direction)
            stats.update(
                calls=1,
                accepted=int(r["line"]["accepts"]),
                returned=len(r["pages"]),
                **r["seconds"],
            )
            yield r
            if i % 32 == 0:
                print(phase, i, round(perf_counter() - start, 1), flush=True)

    with ZipFile(photos) as z:
        digest = c.rows(folder / (phase + ".jsonl.gz"), produce(z))
    return digest, dict(stats, elapsed=machine.now() - start)


def inventory(points, net, caption, direction, alphabet):
    info = {}
    for tag, body in [
        ("caption", caption),
        ("direction", direction),
        *[(k, locator.network) for k, locator in points.items()],
    ]:
        info[tag] = app.count(body)
    education = {p.name: p.stat().st_size for p in (v.volume.CATALOGUE, v.volume.TILES)}
    return dict(
        parameters=info,
        earlier_alphabet=app.CACHE.stat().st_size,
        han_comparison_letters=len(points["change"].alphabet.names),
        complete_views=len(alphabet.names),
        shape_array=alphabet.shapes.nbytes,
        thumbnail_array=alphabet.keys.nbytes,
        optical_table=(DATA / "atlas.npz").stat().st_size,
        paired_model=net,
        count_bytes=(DATA / "markov.npz").stat().st_size,
        book=education,
        fonts={k: (ink.FONT_HOME / k).stat().st_size for k, _ in ink.FACES},
    )


def main(pin):
    t = s.begin("transfer", True)
    if FOLDER.exists():
        raise FileExistsError("Existing experiment")
    cv2.setNumThreads(1)
    b, runs, prior, chosen, q_train = studies(pin)
    files = {}
    timing = {}
    start = machine.sample(0)
    with (
        job(0.94) as run,
        v.volume.library() as book,
        TemporaryDirectory(dir=s.W) as tmp,
    ):
        if run.gpus != (0,):
            raise ValueError("Single card required")
        folder = Path(tmp) / "responses"
        folder.mkdir(mode=0o700)
        clock = machine.now()
        models, info = context(runs, q_train, run.device)
        pointers, caption, direction = actors()
        alphabet = q.dictionary(pointers["change"].alphabet, models.palette)
        eye = q.Camera(alphabet, run.device)
        load = machine.now() - clock
        costs = inventory(pointers, info, caption, direction, alphabet)
        with ZipFile(folder / "glyphs.zip", "x", allowZip64=True) as z:
            archive = Store(z)
            for name, cases, photos in panels(prior, chosen):
                files[name + ".jsonl.gz"], timing[name] = panel_run(
                    name,
                    folder,
                    cases,
                    photos,
                    eye,
                    pointers,
                    models,
                    archive.put,
                    book,
                    caption,
                    direction,
                )
        files["glyphs.zip"] = c.sha(folder / "glyphs.zip")
        s.check(files, folder)
        c.verify(b)
        folder.rename(FOLDER)
        gpu = run.usage()
    end = machine.sample(0)
    s.finish(
        "transfer",
        t,
        b,
        recount=pin,
        files=files,
        packets=len(archive.seen),
        device=gpu,
        restore_s=load,
        panels=timing,
        inventory=costs,
        whole_board_j=machine.consumed(start, end),
        samples=[start, end],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
