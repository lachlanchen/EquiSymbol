"""Record every original optical list, both decisions and intact RGB streams."""

from dataclasses import dataclass
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np
import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from equisymbol.document_eye import pages, runtime, neighbors as n, reread as rr
from research.document_eye import evidence as e
from . import study as h, learning as m
from .study import c, s, z, previous

ARMS = (
    "isolated",
    "page",
    "context",
    "rotated",
    "reread",
    "revisited_isolated",
    "other_q",
    "other_p",
)
ACTIONS = ("original", "revisit", "exchange_q", "exchange_p")
CROPS = "deliveries.zip"
LEDGER = "readings.gz"


def contract():
    return [
        *m.dependencies(),
        h.R / "write.py",
        z.R / "evidence.py",
        h.S / "reread.py",
        h.path("fit"),
    ]


@dataclass
class Input:
    id: int
    page: pages.Page
    question: pages.Page
    reading: n.Reading
    displaced: np.ndarray
    seconds: dict


def prepare(album, units, reader, i):
    u = units[i]
    raw = previous.pixel(album, u)
    t = m.now()
    page = reader.page(raw)
    question = reader.question(pages.printed(u["binary"]))
    assert page.origin == "photograph" and list(page.picture.size) == u["size"]
    u0 = m.now()
    marks = page.view.marks
    scan = n.read(reader.correction, reader.model.prior.directions, marks, control=True)
    finish = m.now()
    displaced = n.winners(n.reweight(marks, scan.shifted_scores))
    return Input(
        i, page, question, scan, displaced, dict(camera=u0 - t, neighbor=finish - u0)
    )


def decision(reader, photo, query, new):
    visual = photo.reading.corrected if new else photo.page.view.marks
    return rr.estimate(reader, photo.page, query.question, visual)


def emit(archive, i, key, photo, query, reader, prediction, controls, arrays):
    reply, recognition = prediction
    spots = list(reply.sites)
    arrays[key + "_field"] = reply.posterior
    arrays[key + "_isolated"] = recognition
    answers = {}
    labels = reader.labels

    def join(ids):
        return "".join(labels[int(idx)] for idx in ids[spots])

    corrected = join(photo.reading.labels)
    if key == "original":
        answers.update(
            isolated=reply.text,
            page=join(photo.page.view.marks[:, 0]),
            context=corrected,
            rotated=join(photo.displaced),
        )
    elif key == "revisit":
        answers.update(reread=corrected, revisited_isolated=reply.text)
    else:
        answers["other_q" if key == "exchange_q" else "other_p"] = corrected
    controls.update(answers)
    files = {}
    rects = []
    if spots:
        glyphs = reply.glyphs
        raw = Carrier.make(lexicon(), glyphs).payload
        show, rects = print_run.proof(glyphs)
        visual = png(show)
        runtime.verify(raw, visual, rects, glyphs)
        for name, stream in [("eqg", raw), ("png", visual)]:
            code = f"{i}/{key}.{name}"
            files[code] = c.digest(stream)
            archive.writestr(ZipInfo(code), stream)
    return dict(
        page=photo.id,
        query=query.id,
        sites=spots,
        stop=reply.stop,
        frames=reply.boxes,
        identity=reply.ink,
        isolated=reply.text,
        body=files,
        locations=[list(r) for r in rects],
    )


def collect(reader, source, units, album, out):
    with ZipFile(h.file(source, h.PHOTOS)) as photos:
        first = current = prepare(photos, units, reader, 0)
        for i, item in enumerate(units):
            donor = (
                prepare(photos, units, reader, i + 1) if i + 1 < len(units) else first
            )
            assert current.id == i
            view = current.page.view
            t = m.now()
            original = decision(reader, current, current, False)
            one = m.now()
            revisit = decision(reader, current, current, True)
            two = m.now()
            replace_q = decision(reader, current, donor, True)
            three = m.now()
            replace_p = decision(reader, donor, current, True)
            four = m.now()
            times = dict(
                current.seconds,
                standard=one - t,
                second=two - one,
                replace_q=three - two,
                replace_p=four - three,
            )
            tests = {}
            arrays = dict(
                coords=view.boxes,
                mark=view.marks,
                frames=current.page.boxes,
                ask=current.question.view.marks,
                scores=current.reading.scores,
                displaced=current.reading.shifted_scores,
                corrected=current.reading.corrected,
            )
            tuples = (
                (current, current, original),
                (current, current, revisit),
                (current, donor, replace_q),
                (donor, current, replace_p),
            )
            actions = {
                k: emit(album, i, k, p, q, reader, v, tests, arrays)
                for k, (p, q, v) in zip(ACTIONS, tuples, strict=True)
            }
            assert tests.keys() == set(ARMS)
            # Direct production path checks on the first 16 original pages, for each use.
            if i < 16:
                for method, key, base in [
                    ("transcribe", "context", original[0]),
                    ("reread", "reread", revisit[0]),
                ]:
                    app = rr.Reader(
                        reader, reader.correction, reader.correction_id, policy=method
                    )
                    question = pages.printed(item["binary"])
                    t = m.now()
                    result = app.ask(question, page=current.page)
                    times["application_" + method] = m.now() - t
                    assert (
                        result.text == tests[key]
                        and result.original == base.text
                        and result.ink == base.ink
                    )
                    assert result.stop == base.stop and result.sites == base.sites
                    if i == 0:
                        record = result.export(full=False)
                        assert record.record["readback"] == tests[key]
                        if result.sites:
                            assert record.files["answer.eqg"] == album.read(
                                f"{i}/{'original' if method=='transcribe' else 'revisit'}.eqg"
                            )
            checkpoint = e.store(album, i, arrays)
            out.append(
                dict(
                    index=i,
                    source=item["sha"],
                    question=item["ink"],
                    delivered=actions,
                    readings=tests,
                    seconds=times,
                    arrays=checkpoint,
                    pre_limit=view.before_limit,
                )
            )
            current = donor
            if (i + 1) % 32 == 0:
                print("complete", i + 1, "of", len(units), flush=True)


def timings(out):
    records = [x["seconds"] for x in out]

    def many(values):
        return dict(
            first=float(values[0]),
            median=float(np.median(values)),
            mean=float(np.mean(values)),
            p95=float(np.percentile(values, 95)),
            n=len(values),
        )

    result = {k: many([x[k] for x in records if k in x]) for k in records[0]}
    result.update(
        full=many([x["camera"] + x["neighbor"] + x["second"] for x in records]),
        prior=many([x["camera"] + x["standard"] for x in records]),
    )
    return result


def main(pin):
    tick, b = h.start("write", *contract(), gpu=True)
    fit = h.read("fit", pin)
    doc, units = h.sources(fit["reservation"])
    pack = z.read("package", doc["package"])
    torch.set_float32_matmul_precision("highest")
    begin = s.energy()
    t = m.now()
    reader = rr.Reader.load(
        z.W,
        device="cuda",
        pin=pack["files"][runtime.NAME],
        weights=h.file(fit, m.STATE),
        sha256=fit["files"][m.STATE],
        policy="reread",
    )
    assert reader.about["parameters"] == fit["total_parameters"]
    ready = m.now()
    records = []

    def make(f):
        with ZipFile(f, "w") as album:
            collect(reader, doc, units, album, records)

    files = {CROPS: c.install(h.W / CROPS, make), LEDGER: c.rows(h.W / LEDGER, records)}
    end = m.now()
    assert len(records) == doc["n"] == len(units)
    h.publish(
        "write",
        tick,
        b,
        fit=pin,
        reservation=fit["reservation"],
        n=len(records),
        files=files,
        actions=ACTIONS,
        arms=ARMS,
        load_s=ready - t,
        elapsed_s=end - ready,
        application_replay=32,
        seconds=timings(records),
        about=reader.about,
        measure=s.measure(begin),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
