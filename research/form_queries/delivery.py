"""Exercise the same field reader on anonymous positioned documents and original names."""

from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile
import gzip
import json
import sys
from pathlib import Path
from PIL import Image
import torch
import numpy as np

from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.visible_reply import Carrier
from equisymbol import glyph_page, form_ink as ink
from equisymbol.language import see
from equisymbol.document_eye import placed, forms
from research.question_change import paths as check
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured
from . import train, emit, data as d, course as c, restore


def plan(sources):
    ids = []
    for lang in d.ALL:
        rows = [i for i, r in enumerate(sources) if r["lang"] == lang and r["queries"]]
        ids.extend((rows[0], rows[-1]))
    assert len(set(ids)) == 16
    return sorted(ids)


def difference(expected, observed):
    a = observed.original
    actual = {
        k: (d.digest(b) if b else None)
        for k, b in zip(("crop", "stream"), emit.picture_pair(a), strict=True)
    }
    return {
        "address": int(expected["address"] != observed.address),
        "key": int(expected["key"] != observed.key),
        "single": int(expected["single"] != observed.single),
        "right": int(expected["right"] != observed.right),
        "rect": int(tuple(expected["position"] or ()) != (observed.position or ())),
        "pixels": int(actual["crop"] != expected["crop"]),
        "folio": int(actual["stream"] != expected["stream"]),
        "drift": abs(expected["mass"] - observed.mass),
        "key_drift": abs(expected["key_mass"] - observed.key_mass),
    }


def batch(reference, sheet, questions):
    outputs = []
    for i in range(0, len(questions), 128):
        outputs.extend(sheet.ask_many(questions[i : i + 128]))
    assert len(outputs) == len(questions)
    for answer in outputs[:-1]:
        if answer.original.cells:
            mark = Carrier.make(lexicon(), answer.original)
            assert not mark.corrections and mark.ink == answer.original.strip_labels()
    return [difference(ref, row) for ref, row in zip(reference, outputs, strict=True)]


def stats(rows):
    return {
        k: (max(r[k] for r in rows) if k.endswith("drift") else sum(r[k] for r in rows))
        for k in rows[0]
    } | dict(n=len(rows))


def latency(samples):
    return dict(
        n=len(samples),
        seconds=sum(samples),
        median=float(np.median(samples)),
        p95=float(np.percentile(samples, 95)),
    )


def observation(im, detector):
    t = perf_counter()
    src = see(glyph_page.scan(im, detector))
    payload = placed.pack(src)
    done = perf_counter()
    recovered = placed.unpack(payload)
    assert src.files == recovered.files
    shown = recovered.image
    assert im.size == shown.size and im.tobytes() == shown.tobytes()
    end = perf_counter()
    return recovered, dict(
        bytes=len(payload), regions=len(src.glyphs), pack=done - t, restore=end - done
    )


def consult(device, desk, recovered, requests, ref, time):
    def now():
        if device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    start = now()
    sheet = desk.model.open(placed.image(recovered))
    loaded = now()
    compared = batch(ref, sheet, requests)
    elapsed = now()
    standalone = desk(requests[0], page=recovered)
    stop = now()
    time["page"].append(loaded - start)
    time["batch_and_verify"].append(elapsed - loaded)
    time["single"].append(stop - elapsed)
    record = standalone.record
    delta = {k: int(record[k] != ref[0][k]) for k in ("address", "key")}
    delta.update(
        rect=int(record["selected"] != ref[0]["position"]),
        drift=abs(record["mass"] - ref[0]["mass"]),
        pixels=int(record["sha256"].get("answer.png") != ref[0]["crop"]),
    )
    if record["selected"] is not None:
        digit = Carrier.receive(lexicon(), standalone.files["answer.eqg"])
        assert not digit.corrections and len(digit.ink) == 1
        assert png(digit.ink.cells[0].original()) == standalone.files["answer.png"]
    return compared, delta


def main(pin):
    root = c.bounds(20, True)
    start = perf_counter()
    local = check.read(train.log("recount"), pin)
    result = check.read(train.log("result"), local["result"])
    assert result["useful"] == local["useful"]
    check.check(d.HERE / "application.md", restore.APP)
    request = d.HERE.parent / "placed-page" / "protocol.md"
    check.check(
        request, "d2164a64dcaa1cae7ae566c85d5bdad98261f8e47464d84e119e58efef8c3caa"
    )
    if train.log("delivery").exists():
        raise FileExistsError("Keep the initial deployment check")
    release, sources = emit.authentic(result["freeze"])
    spec = train.verify(release["release"])
    first = plan(sources)
    bindings = c.digest(
        [
            Path("research/form_queries/delivery.py"),
            "equisymbol/form_reader.py",
            "equisymbol/document_eye/forms.py",
            "equisymbol/document_eye/placed.py",
            "equisymbol/glyph_page.py",
            "equisymbol/visual_dialogue/fragment_page.py",
            "equisymbol/visual_dialogue/layout.py",
            "equisymbol/visible_reply.py",
            request,
        ]
    )
    with job(0.67) as run, ExitStack() as stack:
        power = energy(run.gpus)
        detector = glyph_page.public_detector()
        devices = ("cpu", "cuda")
        opened = {}
        book = {}
        for k in devices:
            t = perf_counter()
            book[k] = forms.FormReader.load(train.MANIFEST, spec["manifest"], k)
            if k == "cuda":
                torch.cuda.synchronize()
            opened[k] = perf_counter() - t
        timing = {
            k: {h: [] for h in ("page", "batch_and_verify", "single")} for k in devices
        }
        records = {k: [] for k in devices}
        individuals = {k: [] for k in devices}
        media = []
        store = {}
        counts = {k: 0 for k in d.ALL}
        with gzip.open(emit.LOG, "rt") as log, ZipFile(d.NAMES) as names:
            for i, (r, line) in enumerate(zip(sources, log, strict=True)):
                if i not in first:
                    continue
                expected = json.loads(line)
                assert expected["id"] == r["id"]
                image = c.read_page(r, store, stack)
                clean = Image.frombytes("RGB", image.size, image.tobytes())
                recovered, transfer = observation(clean, detector)
                media.append(transfer)
                questions = [
                    emit.payload(names, w["pictures"][f])
                    for f in ink.TYPE
                    for w in r["queries"]
                ] + [None]
                assert [d.digest(q) if q else None for q in questions] == [
                    x["request"] for x in expected["replies"]
                ]
                counts[r["lang"]] += len(questions) - 1
                for k in devices:
                    check_rows, one = consult(
                        k, book[k], recovered, questions, expected["replies"], timing[k]
                    )
                    records[k].extend(check_rows)
                    individuals[k].append(one)
                print(len(media), len(records["cuda"]), flush=True)
        cost = measured(root, start, run, power)
    assert len(media) == 16 and cost["allocated"] < 19 * 2**30
    comparison = {
        k: dict(
            all_requests=stats(records[k]),
            individual=stats(individuals[k]),
            load=opened[k],
            timing={h: latency(samples) for h, samples in timing[k].items()},
        )
        for k in devices
    }
    check.save(
        train.log("delivery"),
        dict(
            recount=pin,
            manifest=spec["manifest"],
            application=restore.APP,
            bindings=bindings,
            cost=cost,
            pages=len(media),
            names=counts,
            controls=len(media),
            transfer=dict(
                bytes=sum(r["bytes"] for r in media),
                regions=sum(r["regions"] for r in media),
                pack=latency([r["pack"] for r in media]),
                restore=latency([r["restore"] for r in media]),
            ),
            devices=comparison,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
