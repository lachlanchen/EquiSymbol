"""Record printed prompts, attention, actual source addresses and delivered ink."""

from collections import Counter
from itertools import groupby
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import torch
from equisymbol import paired_excerpts as app
from . import fit
from .data import d, c, prior

OUT = d.E / "output.json"
H = d.W / "predictions"
CAMERA = "camera.jsonl.gz"
ANSWERS = "answers.jsonl.gz"
ARCHIVE = "glyphs.zip"
FILES = (CAMERA, ANSWERS, ARCHIVE)
SCAN = prior.E / "result.json"
CODE = Path("equisymbol/paired_excerpts.py")
data = fit.data


def bindings(weights, earlier):
    fit_card = c.read(fit.FIT, weights)
    course = data.source(fit_card["source"])
    c.verify(fit_card["bindings"])
    return {
        **fit_card["bindings"],
        **course["bindings"],
        str(fit.FIT): weights,
        str(fit.WEIGHTS): fit_card["weights"],
        str(SCAN): earlier,
        str(prior.s.MOUNT): prior.s.EXPECTED,
        str(app.E.parent / "visual-typesetting/inventory.json"): app.INVENTORY,
        **c.pins(
            [
                CODE,
                d.R / "capture.py",
                c.M / "letterpress.py",
                "equisymbol/scan_alphabet.py",
                "equisymbol/visible_reply.py",
                "radial/ilm/tokens.py",
                *[
                    "radial/stream_" + n + ".py"
                    for n in (
                        "folio",
                        "imprint",
                        "plate",
                        "caption",
                        "routing",
                        "drawing",
                        "answers",
                        "atlas",
                        "illustrator",
                        "tape",
                        "exchange",
                        "raster",
                    )
                ],
                c.BASE / "pointer/fit.json",
            ]
        ),
    }


def sources(reg):
    new = c.read(d.OUT, reg[str(d.OUT)])
    old = c.read(prior.d.OUT, reg[str(prior.d.OUT)])
    assert not ({r["png"] for r in new["cases"]} & {r["png"] for r in old["cases"]})
    for flag, collection in [(False, new), (True, old)]:
        for i, row in enumerate(collection["cases"]):
            assert row["ordinal"] == i
            yield flag, i, row


def prompts(reg):
    course = data.source(reg[str(data.SEALED)])

    def one(x):
        old, i, j, q = x
        return old, i

    req = data.panel(course)
    draw = data.make(prior.palette())
    for (old, i), group in groupby(data.held(), key=one):
        rows = []
        for _, _, j, q in group:
            picture = draw(q)
            assert next(req) == dict(
                prior=old, page=i, request=j, ink=picture.fingerprint
            )
            rows.append(picture)
        yield old, i, rows
    assert next(req, None) is None


def archive(reply, z, memo):
    rec = reply.record()
    rec["packet"] = (
        prior.save(z, memo, reply.packet.payload) if reply.packet is not None else None
    )
    return rec


def turn(page, q, z, memo):
    start = perf_counter()
    plan = app.intent(page.reader.net, q)
    learned = perf_counter()
    original = page.locate(q)
    address = perf_counter()
    response = app.write(plan, page.leaf, original, page.reader.printer)
    written = perf_counter()
    # The baseline and the shifted control use exactly the same visual addresses.
    basic = app.Instruction(0, ("drawing",), {})
    base = app.write(basic, page.leaf, original, page.reader.printer)
    changed = app.write(plan, page.leaf, original, page.reader.printer, shift=True)
    stop = perf_counter()
    if original is not None:
        assert original.visual.strip_labels() == base.packet.ink
    applied = written - start - (address - learned if plan.location else 0)
    return dict(
        ink=q.fingerprint,
        plan=plan.record(),
        named=original.receipt() if original is not None else None,
        paired=archive(response, z, memo),
        compact=archive(base, z, memo),
        shift=archive(changed, z, memo),
        seconds=dict(
            order=learned - start,
            names=address - learned,
            write=written - address,
            controls=stop - written,
            deployed=applied,
        ),
    )


@torch.inference_mode()
def run(weights, earlier):
    start = c.start()
    if OUT.exists() or H.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reg = bindings(weights, earlier)
    c.verify(reg)
    status = Counter()
    counts = Counter()
    t = perf_counter()
    reader = app.Reader.load(weights)
    loaded = perf_counter() - t
    print("reader", reader.parameters, loaded, flush=True)
    memo = set()
    leaves = []
    reports = []
    totals = Counter()
    with TemporaryDirectory(dir=d.W) as td:
        folder = Path(td) / "outputs"
        folder.mkdir()
        with ZipFile(folder / ARCHIVE, "x") as z:
            for (old, i, r), (old2, i2, batch) in zip(
                sources(reg), prompts(reg), strict=True
            ):
                assert old == old2 and i == i2
                blob = d.plates.available(r)
                raw = c.check(blob, r["png"]).read_bytes()
                t = perf_counter()
                page = reader.open(raw)
                calc = perf_counter() - t
                camera = page.leaf.evidence()
                leaves.append(
                    dict(
                        prior=old, page=i, source=r["png"], camera=camera, seconds=calc
                    )
                )
                status[page.leaf.status] += 1
                totals["open"] += calc
                for j, q in enumerate(batch):
                    rec = turn(page, q, z, memo)
                    totals.update(rec["seconds"])
                    counts[rec["paired"]["status"]] += 1
                    reports.append(dict(prior=old, page=i, request=j, **rec))
                if (i + 1) % 8 == 0 or not i:
                    print(
                        "page",
                        old,
                        i + 1,
                        len(reports),
                        len(memo),
                        dict(counts),
                        flush=True,
                    )
        assert len(leaves) == 128 and len(reports) == 2432
        private = {
            CAMERA: c.rows(folder / CAMERA, leaves),
            ANSWERS: c.rows(folder / ANSWERS, reports),
            ARCHIVE: c.sha(folder / ARCHIVE),
        }
        meta = dict(
            bindings=reg,
            weights=weights,
            files=private,
            archive_bytes=(folder / ARCHIVE).stat().st_size,
            packets=len(memo),
            responses=len(reports),
            opening=loaded,
            elapsed=totals,
            counts=counts,
            camera=status,
            parameters=reader.parameters,
            labels=reader.camera.words.labels,
            minimum=reader.camera.words.minimum,
            total=sum(reader.parameters.values()),
            cost=c.cost(start),
        )
        c.verify(reg)
        folder.rename(H)
    print("sealed", c.save(OUT, meta), meta["total"], meta["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
