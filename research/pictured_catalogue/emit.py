"""Commit stopped names, directions, caption decisions and the drawings before grading.

The only input to the predictor for a particular request is the photographed
question. The book is the complete fit edition. Neither expected headings nor
held responses enter this process.
"""

from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import numpy as np
import torch

from equisymbol import sightline_model as app
from equisymbol.visual_dialogue import ink, pictured_catalogue as m, chronology
from research.follow_ink import machine
from research.reading_field import fetch
from research.train_stream_corpus import energy
from . import study as s
from .study import c

FILES = ("answers.jsonl.gz", "logits.bin", "drawings.zip")
POLICY = Path("equisymbol/sightline_model.py")


def bound():
    return c.pins(
        [
            s.A / "protocol.md",
            s.A / "method.md",
            s.R / "emit.py",
            s.path("sources"),
            fetch.PATH,
            "research/train_stream_corpus.py",
            "research/reading_field/fetch.py",
            "equisymbol/sightline.py",
            "radial/stream_capture.py",
            "radial/stream_image_input.py",
            *(
                c.M / (n + ".py")
                for n in "shared_reader sightline layout intake session mixed exchange foveal print_page printed_question reading_field reading picture_memory diagram_coupling pictured_catalogue catalogue_law chronology volume visual_order".split()
            ),
            *machine.FILES,
        ]
    )


def logit(fd, values):
    v = np.ascontiguousarray(values, dtype="<f4")
    if v.ndim != 1 or len(v) <= max(m.surface.STOPS) or not np.isfinite(v).all():
        raise ValueError("A complete finite projection is required")
    words = v.view("<u4")
    if (words & 65535).any():
        data, kind = v.tobytes(), "float"
    else:
        data, kind = (words >> 16).astype("<u2").tobytes(), "bf"
    offset = fd.tell()
    if fd.write(data) != len(data):
        raise OSError("Incomplete address archive")
    return dict(dtype=kind, offset=offset, size=len(data), sha256=c.digest(data))


def unpack(fd, record):
    if fd.tell() != record["offset"]:
        raise ValueError("Wrong record order")
    raw = fd.read(record["size"])
    if len(raw) != record["size"] or c.digest(raw) != record["sha256"]:
        raise ValueError("Invalid projection")
    if record["dtype"] == "bf":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    if record["dtype"] == "float":
        return np.frombuffer(raw, "<f4")
    raise ValueError("Wrong layout")


class Store:
    def __init__(self, archive):
        self.archive = archive
        self.seen = set()

    def put(self, raw):
        key = c.digest(raw)
        if key not in self.seen:
            self.archive.writestr(ZipInfo(key + ".eqg"), raw)
            self.seen.add(key)
        return key


def titlepair(view, save):
    plain = view.unrestricted
    predicted = view.title
    return dict(
        greedy=dict(
            decision=plain.record(),
            ink=save(plain.displayed.payload),
            name=plain.text if plain.complete else None,
        ),
        pooled=dict(
            decision=predicted.record(),
            ink=save(view.letters.payload) if view.letters else None,
            name=predicted.name,
        ),
    )


def observations(table, caption):
    for condition in s.VIEWS:
        yield condition, chronology.observe(caption, table, hide=condition == "blind")


def record(observation):
    page, boxes, sheet = observation
    return dict(page=ink.visual_hash(page), boxes=boxes, **asdict(sheet))


def write_answers(cat, view, titles, save):
    # No cross-question reuse. Preserve both label conditions. Score captions
    # once per distinct heading. Emit every requested physical sequence.
    t = perf_counter()
    visits = {}
    routes = {}
    for method in s.METHODS:
        selector, sort = s.orientation(method)
        chosen = titles[selector]["name"]
        reverse = view.order[sort]
        if chosen not in visits:
            table, status = m.turn(cat.book, cat.allowed, chosen)
            variants = (
                dict(observations(table, cat.caption)) if table is not None else {}
            )
            visits[chosen] = (table, status, variants)
        table, status, variants = visits[chosen]
        outputs = {}
        for key, obs in variants.items():
            proposed = chronology.write(table, obs, reverse)
            trace = proposed.trace()
            assert save(proposed.packet.payload) == trace["payload"]
            outputs[key] = trace
        routes[method] = dict(
            status=status, reverse=reverse, selector=selector, outputs=outputs
        )
    pages = [
        dict(
            name=name, status=status, views={k: record(x) for k, x in variants.items()}
        )
        for name, (_, status, variants) in visits.items()
    ]
    return routes, pages, perf_counter() - t


@torch.inference_mode()
def run(reader, cat, raw, case, fd, save):
    start = perf_counter()
    if c.digest(raw) != case["png"]:
        raise ValueError("Wrong picture")
    request = reader.inspect(raw)
    image = request.picture()
    if ink.visual_hash(image) != case["rgb"]:
        raise ValueError("Input changed in the camera")
    region = request.inspect()
    assert region["positioned"]
    calls = []

    def observe(kind, history, v):
        calls.append(dict(kind=kind, history=history, **logit(fd, v)))

    seen = perf_counter()
    view = m.predict(reader, cat.inventory, image, compare=True, archive=observe)
    names = titlepair(view, save)
    routes, pages, book_s = write_answers(cat, view, names, save)
    clocks = dict(
        view.clocks,
        book_comparison_s=book_s,
        inspect_s=seen - start,
        elapsed_s=perf_counter() - start,
    )
    return dict(
        **case,
        clocks=clocks,
        region=region,
        calls=calls,
        titles=names,
        direction=view.order,
        pages=pages,
        arms=routes,
    )


def run_all(folder, cat, cases, photos):
    with ZipFile(photos) as z, (folder / FILES[1]).open("xb") as fd, ZipFile(
        folder / FILES[2], "x"
    ) as out:
        store = Store(out)
        start = perf_counter()

        def rows():
            for i, case in enumerate(cases, 1):
                raw = z.read(case["png"] + ".png")
                yield run(cat.reader, cat, raw, case, fd, store.put)
                if i == 1 or i % 32 == 0:
                    print(
                        "processed",
                        i,
                        "elapsed",
                        round(perf_counter() - start, 2),
                        flush=True,
                    )

        c.rows(folder / FILES[0], rows())
    return dict(unique_ink=len(store.seen), wall_s=perf_counter() - start)


def main(sources, method):
    t = s.begin("answers", gpu=True)
    if s.OUTPUT.exists():
        raise FileExistsError(s.OUTPUT)
    bindings = bound()
    assert (
        bindings[str(s.A / "method.md")] == method
        and bindings[str(fetch.PATH)] == fetch.PIN
    )
    meta = s.read("sources", sources)
    cases, photos = s.inputs(meta)
    cli = c.sha(POLICY)
    boards = [energy([0])]
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "production"
        folder.mkdir()
        loading = perf_counter()
        with app.opened(arm="original") as reader, reader.books() as cat:
            assert (
                reader.about["adapter_sha256"] is None
                and reader.about["revision"] == fetch.spec()["revision"]
            )
            assert (
                c.digest(c.orjson.dumps(cat.inventory.names))
                == meta["inventory"]["digest"]
            )
            details = dict(
                model=reader.about,
                labels=m.marks(reader.proc),
                caption=sum(x.numel() for x in cat.caption.parameters()),
                name_prompt=m.ASK,
                instructions=list(m.instructions()),
                gpu=torch.cuda.get_device_name(),
                cli=cli,
            )
            boards.append(energy([0]))
            details["restore_s"] = perf_counter() - loading
            timing = run_all(folder, cat, cases, photos)
            torch.cuda.synchronize()
            boards.append(energy([0]))
            details.update(
                max_allocated=torch.cuda.max_memory_allocated(),
                max_reserved=torch.cuda.max_memory_reserved(),
            )
        c.check(POLICY, cli)
        files = {name: c.sha(folder / name) for name in FILES}
        c.verify(bindings)
        folder.rename(s.OUTPUT)
    s.publish(
        "answers",
        t,
        bindings,
        files=files,
        read=details,
        total=len(cases),
        generation=timing,
        board=boards,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
