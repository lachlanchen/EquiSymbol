"""Freeze one shared visual pass and all lookup decisions for each anonymised picture."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from time import perf_counter
from zipfile import ZipFile
import torch
from equisymbol import sightline_model as app
from equisymbol.visual_dialogue import ink, visible_subject as v, subject_patches as p
from research.pictured_catalogue import emit as prior
from research.reading_field import fetch
from research.train_stream_corpus import energy
from . import atlas, fit, study as s
from .study import c

PREVIOUS = c.BASE / "visual-focus" / "fit.json"
PREVIOUS_SHA = "452f8bfe4a4b8a1c7885c3be0cbf8b1c2cdc7d8b963f1a90309c90d643c30166"
FILES = prior.FILES


def bind(pin):
    fitted, bound = s.load("fit", pin)
    extra = [
        s.R / "emit.py",
        fit.WEIGHTS,
        PREVIOUS,
        *[
            c.M / (k + ".py")
            for k in ("subject", "verify_name", "visible_subject", "subject_patches")
        ],
    ]
    bound.update(prior.bound())
    bound.update(c.pins(extra))
    assert (
        bound[str(fit.WEIGHTS)] == fitted["weights"]
        and bound[str(PREVIOUS)] == PREVIOUS_SHA
    )
    return fitted, bound


def detectors(fitted):
    data, _ = s.load("alphabet", fitted["alphabet"])
    a = p.load(c.check(atlas.CACHE, data["file"]), data["digest"])
    b = c.read(PREVIOUS, PREVIOUS_SHA)
    return dict(
        joint=v.locator(fit.WEIGHTS, fitted["weights"], a),
        previous=v.locator(v.subject.ROOT / "point.safetensors", b["weights"], a),
    )


def evidence(r, put):
    return dict(
        points={key: pt.record() for key, pt in r.points.items()},
        candidates={key: t.record() for key, t in r.candidates.items()},
        evidence=r.evidence,
        pointer_crops={
            key: put(v.Carrier.make(v.lexicon(), pt.stream).payload)
            if pt.stream
            else None
            for key, pt in r.points.items()
        },
    )


def replies(book, caption, r, put):
    pages = {}
    decisions = {}
    assert set(r.decisions) == set(s.PROBES)
    for key in s.PROBES:
        decision = r.decisions[key]
        name = decision.name
        if name not in pages:
            title = v.title_stream(name)
            table, status = v.entry(book, title)
            trace = sheet = None
            if table is not None:
                view = v.chronology.observe(caption, table)
                sheet = prior.record(view)
                output = v.chronology.write(table, view, r.order["reverse"])
                trace = output.trace()
                assert put(output.packet.payload) == trace["payload"]
            pages[name] = dict(
                name=name,
                status=status,
                packet=put(title.payload) if title else None,
                sheet=sheet,
                reply=trace,
            )
        decisions[key] = decision.record()
    return dict(arms=decisions, pages=list(pages.values()))


@torch.inference_mode()
def run(cat, eye, raw, case, fd, put):
    t = perf_counter()
    assert c.digest(raw) == case["png"]
    request = cat.reader.inspect(raw)
    image = request.picture()
    region = request.inspect()
    assert region["positioned"] and ink.visual_hash(image) == case["rgb"]
    logs = []

    def archive(kind, history, logits):
        logs.append(dict(kind=kind, history=history, **prior.logit(fd, logits)))

    seen = perf_counter()
    view = eye.inspect(image, archive=archive, compare=True)
    details = evidence(view, put)
    selected = perf_counter()
    answers = replies(cat.book, cat.caption, view, put)
    end = perf_counter()
    clocks = dict(
        view.clocks, book_s=end - selected, inspect_s=seen - t, elapsed_s=end - t
    )
    return dict(
        **case,
        region=region,
        **details,
        direction=view.order,
        calls=logs,
        clocks=clocks,
        **answers,
    )


def run_all(folder, cat, eye, cases, source):
    t = perf_counter()
    with ZipFile(source) as z, (folder / FILES[1]).open("xb") as scores, ZipFile(
        folder / FILES[2], "x", allowZip64=True
    ) as packets:
        store = prior.Store(packets)

        def records():
            for i, q in enumerate(cases, 1):
                raw = z.read(q["png"] + ".png")
                yield run(cat, eye, raw, q, scores, store.put)
                if i == 1 or i % 32 == 0:
                    print("processed", i, round(perf_counter() - t, 3), flush=True)

        c.rows(folder / FILES[0], records())
    return dict(unique_packets=len(store.seen), wall_s=perf_counter() - t)


def main(pin):
    start = s.begin("answers", True)
    if s.ARCHIVE.exists():
        raise FileExistsError(s.ARCHIVE)
    model, bound = bind(pin)
    meta, _ = s.load("sources", model["source"])
    cases, source = s.inputs(meta)
    policy = c.sha(prior.POLICY)
    boards = [energy([0])]
    with TemporaryDirectory(dir=s.W) as tmp:
        target = Path(tmp) / "proposals"
        target.mkdir()
        load = perf_counter()
        with app.opened(arm="original") as reader, reader.books() as cat:
            assert (
                reader.about["adapter_sha256"] is None
                and reader.about["revision"] == fetch.spec()["revision"]
            )
            lenses = detectors(model)
            eye = v.Eye(
                reader,
                lenses["joint"],
                previous=lenses["previous"],
                closed=cat.inventory,
            )
            assert len(cat.inventory.names) == meta["headings"]
            details = dict(
                model=reader.about,
                labels=v.m.marks(reader.proc),
                alphabet=len(eye.open.names),
                closed=len(cat.inventory.names),
                heading=v.m.ASK,
                directions=list(v.m.instructions()),
                backbone=torch.cuda.get_device_name(),
                interface=policy,
                parameters={
                    k: sum(x.numel() for x in p.network.parameters())
                    for k, p in lenses.items()
                },
                caption=sum(x.numel() for x in cat.caption.parameters()),
            )
            boards.append(energy([0]))
            details["restore_s"] = perf_counter() - load
            generation = run_all(target, cat, eye, cases, source)
            torch.cuda.synchronize()
            boards.append(energy([0]))
            details.update(
                allocated_peak=torch.cuda.max_memory_allocated(),
                reserved_peak=torch.cuda.max_memory_reserved(),
            )
        c.check(prior.POLICY, policy)
        files = {k: c.sha(target / k) for k in FILES}
        c.verify(bound)
        target.rename(s.ARCHIVE)
    s.publish(
        "answers",
        start,
        bound,
        files=files,
        source=model["source"],
        fit=pin,
        total=len(cases),
        read=details,
        board=boards,
        generation=generation,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
