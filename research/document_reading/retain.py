"""Hold the earlier complete printed-page camera observations fixed in both readers."""

from __future__ import annotations
from collections import Counter, defaultdict
from io import BytesIO
import json
import os
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from radial.stream_folio import Folio
from research.answer_transfer import verify as physical, grade as metrics
from research.visual_reading import emit as old, replay
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from research.glyph_law.inputs import bounds
from . import archives as a, release, larger, inference as core, witness

PRIOR = old.STUDIES["prior"]
OUT = a.PUBLIC / "retain.json"
SCORES = a.PRIVATE / "printed.jsonl.gz"
TILES = a.PRIVATE / "printed.zip"
FILES = (
    "research/document_reading/retain.py",
    "research/visual_reading/emit.py",
    "research/visual_reading/replay.py",
    "research/answer_transfer/emit.py",
    "research/answer_transfer/grade.py",
    "research/answer_transfer/verify.py",
    "research/document_reading/inference.py",
    "research/document_reading/witness.py",
)
METHODS = ("original", "spatial")


def binding(bundle, pin):
    compiled = release.check(bundle)
    earlier = old.closed(PRIOR, pin)
    if compiled["binding"]["pins"][2] != sha(a.PUBLIC / "read.json"):
        raise ValueError("Different scan release")
    return dict(
        bundle=bundle,
        previous=pin,
        files=earlier["files"],
        code={k: sha(k) for k in FILES},
        directions=compiled["directions"],
        controls=list(METHODS),
    )


def check(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unknown retention ledger")
    z = read(OUT)
    b = z["binding"]
    if not z["complete"] or b != binding(b["bundle"], b["previous"]) or z["tiles"] != sha(TILES):
        raise ValueError("Changed retention panel")
    cases = list(load_rows(SCORES, z["cases"]))
    if (
        len(cases) != 256
        or len({x["id"] for x in cases}) != 256
        or any(len(x["calls"]) != 2 for x in cases)
    ):
        raise ValueError("Missing retained questions")
    return cases


def inputs(b):
    press, docs, photos = old.enrollment(PRIOR)
    archive = PRIOR.archive
    found = defaultdict(dict)
    for c in load_rows(archive / "calls.gz", b["files"]["calls.gz"]):
        if c["camera"] == "joint" and c["condition"] == "aligned" and c["format"] == "clean":
            if c["slot"] in found[c["id"]]:
                raise ValueError("Repeated answer")
            found[c["id"]][c["slot"]] = c
    if len(found) != 256 or len(docs) != len(found):
        raise ValueError("Incomplete prior panel")
    with ZipFile(archive / "pages.zip") as pages, ZipFile(archive / "crops.zip") as crops:
        for doc, photo in zip(docs, photos, strict=True):
            key = doc["id"]
            typed, questions, im, layout = press.item(doc)
            calls = found[key]
            if set(calls) != {0, 1}:
                raise ValueError("Expected two questions")
            raw = physical.verified_bytes(pages, photo["clean"])
            if photo["id"] != key or old.large.png(im) != raw:
                raise ValueError("Whole earlier image changed")
            pin = calls[0]["reply"].get("scan")
            for k, q in enumerate(questions):
                if (
                    calls[k]["reply"].get("scan") != pin
                    or q.fingerprint != calls[k]["reply"]["question"]
                ):
                    raise ValueError("Prior source changed")
            info = dict(id=key, key=doc["key"], page=photo["clean"], scan=pin)
            if pin is None:
                yield info, im.size, layout, None, (), (), questions
                continue
            scan = json.loads(physical.verified_bytes(crops, pin))
            with Image.open(BytesIO(raw)) as img:
                ink, working = replay.reconstruction(scan, img.convert("RGBA"), typed)
            yield info, im.size, layout, scan["boxes"], ink, working, questions


def answer(model, q, working):
    if not working:
        return None
    # Locations are selections in the *same* recovered line. Full window coverage for both arms.
    return model.ask(q, core.api.Sheet(None, None, None, working))


def evidence(answer, w, ink, working):
    if answer is None:
        return dict(status="camera")
    if answer["status"] != "ok":
        raise ValueError("Printed nonempty query expected")
    i, j = answer["start"], answer["end"]
    if answer["visual"].fingerprint != Folio(tuple(working[i:j])).fingerprint:
        raise ValueError("Incorrect returned line")
    return dict(
        start=i,
        end=j,
        score=answer["score"],
        probability=answer["probability"],
        windows=answer["windows"],
        original=w.glyphs(Folio(tuple(ink[i:j]))),
        visual=w.glyphs(answer["visual"]),
        status="ok",
    )


def main(bundle, pin):
    started = perf_counter()
    os.umask(0o077)
    bounds(20, True)
    if OUT.exists() or SCORES.exists() or TILES.exists():
        raise FileExistsError("First replies only")
    b = binding(bundle, pin)
    meta = release.check(bundle)["binding"]
    with job(0.84) as run:
        if run.world != 1:
            raise ValueError("Single board")
        models = core.init_models(
            dict(
                manifest={arm: sha(release.header(arm)) for arm in release.ARMS},
                interaction=meta["pins"][3],
            ),
            run.device,
        )
        rows = []
        with witness.Store(TILES, True) as w:
            for info, _, _, _, ink, working, questions in inputs(b):
                yy = []
                for q in questions:
                    actual = {
                        arm: evidence(answer(models[arm], q, working), w, ink, working)
                        for arm in METHODS
                    }
                    yy.append(dict(query=q.fingerprint, answers=actual))
                rows.append(dict(**info, calls=yy))
                if len(rows) % 64 == 0:
                    print("retained", len(rows), flush=True)
        if len(rows) != 256:
            raise ValueError("Expected all printed pages")
        h = save_rows(SCORES, rows)
        if list(load_rows(SCORES, h)) != rows:
            raise ValueError("Archive")
        write(
            OUT,
            dict(
                binding=b,
                observations=512,
                calls=1024,
                cases=h,
                tiles=sha(TILES),
                complete=True,
                cost=larger.guard(started),
            ),
        )
        print("terminal", sha(OUT), flush=True)


def score(pin):
    """Only after both corpora's answer banks are frozen."""
    frozen = check(pin)
    b = read(OUT)["binding"]
    if sha(old.sources.Y) != read(old.sources.OUT)["targets"]:
        raise ValueError("Prior references changed")
    refs = read(old.sources.Y)
    result = []
    with witness.Store(TILES) as w:
        for z, row, x in zip(inputs(b), frozen, refs, strict=True):
            info, size, layout, boxes, ink, working, questions = z
            if any(info[k] != row[k] for k in info) or (x["key"], x["id"]) != (row["key"], row["id"]):
                raise ValueError("Different source")
            visible = {i for i, cell in enumerate(layout) if cell.visible}
            cover = physical.ink_index(size, layout)
            y = {arm: [] for arm in METHODS}
            for q, record, spans in zip(questions, row["calls"], x["targets"], strict=True):
                if q.fingerprint != record["query"]:
                    raise ValueError("Different question")
                for arm in METHODS:
                    answer = record["answers"][arm]
                    sites = []
                    if working:
                        i, j = answer["start"], answer["end"]
                        if (
                            not 0 <= i < j <= len(working)
                            or j - i > 96
                            or w.glyphs(Folio(tuple(ink[i:j]))) != answer["original"]
                            or w.glyphs(Folio(tuple(working[i:j]))) != answer["visual"]
                        ):
                            raise ValueError("Different visual interval")
                        sites = physical.crop_coverage(size, layout, boxes[i:j])
                        if sites != cover(boxes[i:j]):
                            raise ValueError("Physical address changed")
                    elif answer["status"] != "camera":
                        raise ValueError("Missing scan")
                    hit, _ = metrics.score(
                        dict(failed=not working, sites=sites, view="image"), spans, visible
                    )
                    y[arm].append(bool(hit))
            result.append(dict(key=row["key"], id=row["id"], **y))
    overall = {}
    parts = []
    if any(n != 64 for n in Counter(r["key"] for r in result).values()):
        raise ValueError("Earlier counts")
    for j, k in enumerate(old.sources.COLLECTIONS):
        subset = [r for r in result if r["key"] == k]
        vals = {arm: np.array([r[arm] for r in subset], int) for arm in METHODS}
        diff = vals["spatial"] - vals["original"]
        u = diff.mean(1)[metrics.draws(64, metrics.SEED + j, 10000)].mean(1)
        parts.append(u)
        overall[k] = dict(
            n=128,
            counts={k: int(v.sum()) for k, v in vals.items()},
            gains=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            interval=metrics.interval(u),
        )
    counts = {arm: sum(z["counts"][arm] for z in overall.values()) for arm in METHODS}
    delta = (counts["spatial"] - counts["original"]) / 512
    return result, dict(
        n=512,
        counts=counts,
        change=delta,
        interval=metrics.interval(np.mean(parts, axis=0)),
        collections=overall,
        no_drop=delta >= -0.03,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
