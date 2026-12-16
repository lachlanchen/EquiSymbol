"""Question, passage and optional erasure in one visible turn. No answer input."""

from __future__ import annotations

from hashlib import sha256
from itertools import islice
import json
import sys
from time import perf_counter
from zipfile import ZipFile

import torch
from radial.ilm.paper import BookInput
from radial.stream_folio import Folio
from research import stream_reply_roster as phrasing
from research.glyph_law.student.emit import base, old, external, limits, src
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.visual_reading import emit as original, reserve as r
from . import replies, reserve as data

STUDY = original.STUDIES["new"]
PUBLIC = data.PUBLIC / "free"
LOCAL = data.LOCAL / "free"
FREEZE = PUBLIC / "freeze.json"
CONDITIONS = ("glyph", "erased", "clean", "jpeg")
COUNT = 1024 * len(CONDITIONS)
CAP = 48


def attest(trial, visual):
    other = original.closed(STUDY, visual)
    code = replies.binding(trial)
    eye = other["bindings"]
    assert code["meta"]["writer_weights"] == eye["writer"]
    assert code["meta"]["reader_weights"] == eye["reader"]
    return dict(
        dependencies=code,
        visual=visual,
        training=trial,
        source=eye["cohort"],
        camera=eye["cameras"]["joint"],
        limits=CAP,
        conditions=list(CONDITIONS),
        implementation=sha(__file__),
    )


def destination(arm):
    if arm not in replies.ARMS:
        raise ValueError("Unknown writing arm")
    return PUBLIC / (arm + ".json"), LOCAL / (arm + ".jsonl.gz")


def fingerprint(scene, raw):
    scan = original.scan_record(scene, raw)
    body = json.dumps(scan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(body).hexdigest()


def observation(model, image):
    try:
        scene = model.prepare(image)
    except ValueError as exc:
        return None, None, type(exc).__name__
    return scene.working.visual.cells, fingerprint(scene, image), None


def letter(face, s):
    return face.stream(s).blind().visual


def turns(d, face, streams):
    """Create the exact prompts in both the generator and the independent replay."""
    lang = d["key"][:2]
    assert lang in ("en", "zh") and len(d["questions"]) == 2
    for slot, q in enumerate(d["questions"]):
        for view in CONDITIONS:
            if view in r.VIEWS:
                source, signature, error = streams[view]
                raster = view
            else:
                source, signature, error = streams["glyph"]
                raster = None
            if view == "erased":
                qx = " " * len(q)
            else:
                qx = q
            suffix = phrasing.reading("", qx, lang)
            tail = letter(face, suffix)
            assert len(tail) == len(suffix) and len(qx) == len(q)
            if source is None:
                sheet = None
                length = 0
                code = None
            else:
                ink = Folio(tuple(source) + tail.cells)
                length = len(ink) + 4
                code = ink.fingerprint
                sheet = None if length > 4096 else external.redraw.native.Page.query(ink)
                if sheet is None:
                    error = "capacity"
                else:
                    assert len(sheet.positions) == length and error is None
            index = sha256(f"{d['id']}/{slot}/{view}".encode()).hexdigest()
            item = old.plan.Question(index, CAP, sheet, length) if source is not None else None
            info = dict(
                id=d["id"],
                key=d["key"],
                uid=index,
                slot=slot,
                view=view,
                scan=signature,
                raster=raster,
                ink=code,
                size=length,
                failure=error,
            )
            yield item, info


def cases(model, docs, metadata, meter):
    face = BookInput("trained")
    with ZipFile(STUDY.archive / "pages.zip") as pages:
        for d, record in zip(docs, metadata, strict=True):
            assert record["id"] == d["id"]
            # Only the glyph and erased conditions use a transcription.
            streams = {"glyph": (letter(face, d["passage"]).cells, None, None)}
            for view in r.VIEWS:
                image = pages.read(record[view])
                assert sha256(image).hexdigest() == record[view]
                t = perf_counter()
                streams[view] = observation(model, image)
                meter["image_seconds"] += perf_counter() - t
                meter["scans"] += 1
            yield from turns(d, face, streams)


def produce(ink, queries, meter):
    cache = old.CameraCache(
        ink.camera, capacity=old.OPTIONS["cache_bytes"], maximum=old.OPTIONS["max_items"]
    )
    count = 0
    while batch := list(islice(queries, old.OPTIONS["lookahead"])):
        call = [i for i, _ in batch]
        t = perf_counter()
        available = [i for i in call if i is not None]
        valid = iter(old.evaluate(available, ink, cache))
        answers = [next(valid) if i is not None else None for i in call]
        assert not list(valid)
        meter["batch_seconds"] += perf_counter() - t
        for (question, labels), answer in zip(batch, answers, strict=True):
            assert (answer is None) == (labels["failure"] is not None)
            raw = None
            if answer is not None:
                raw = external.record.write(question.page, answer)
                assert external.record.read(question.page, raw) == answer
            yield dict(**labels, reply=raw)
            count += 1
            if count % 512 == 0:
                print("wrote", count, round(meter["batch_seconds"], 2), flush=True)
    assert count == COUNT


def emit(arm, pin, trial, visual):
    t = perf_counter()
    pub, file = destination(arm)
    if FREEZE.exists() or pub.exists() or file.exists():
        raise FileExistsError("Keep the original answer ledger")
    src.bounds(16, True)
    b = attest(trial, visual)
    original.numerical()
    _, docs, photos = original.enrollment(STUDY)
    with old.job(0.72) as run, torch.inference_mode():
        assert run.world == 1
        start = old.energy(run.gpus)
        m = replies.restore(arm, pin, b["dependencies"], run.device)
        model = m.with_features(original.fit.paths("joint")[1], b["camera"])
        inv = model.inventory()
        assert inv["locked"] and inv["total"] == (21156826 if arm == "guided" else 21222362)
        assert inv["camera_file"] == b["camera"] and inv["camera_mode"] == "joint"
        torch.cuda.synchronize()
        timing = dict(load_seconds=perf_counter() - t, scans=0, image_seconds=0.0, batch_seconds=0.0)
        rows = cases(model, docs, photos, timing)
        digest = save_rows(file, produce(model.writer.writer, rows, timing))
        torch.cuda.synchronize()
        end = old.energy(run.gpus)
        assert timing["scans"] == 1024
        assert b == attest(trial, visual)
        cost = old.resources(t)
        limits(cost)
        write(
            pub,
            dict(
                binding=b,
                arm=arm,
                release=pin,
                inventory=inv,
                file=digest,
                count=COUNT,
                timing=timing,
                cost=cost,
                start=start,
                end=end,
                joules=base.joules(start, end),
            ),
        )
        print("terminal", arm, sha(pub), flush=True)


def verify(frozen):
    b = frozen["binding"]
    assert b == attest(b["training"], b["visual"])
    assert set(frozen["arms"]) == set(replies.ARMS)
    releases = {}
    for k, pin in frozen["arms"].items():
        f, path = destination(k)
        if not __debug__ or not pin or sha(f) != pin:
            raise ValueError("Missing independent prediction seal")
        x = read(f)
        assert x["arm"] == k and x["binding"] == b and x["count"] == COUNT
        assert x["inventory"]["writer_weights"] == replies.trained(k, x["release"], b["dependencies"])
        assert x["inventory"]["camera_file"] == b["camera"] and x["inventory"]["locked"]
        assert sha(path) == x["file"]
        limits(x["cost"])
        releases[k] = x
    return releases


def calls(releases):
    streams = [load_rows(destination(k)[1], releases[k]["file"]) for k in replies.ARMS]
    for rows in zip(*streams, strict=True):
        first, *rest = rows
        if not all(
            {k: v for k, v in r.items() if k != "reply"}
            == {k: v for k, v in first.items() if k != "reply"}
            for r in rest
        ):
            raise ValueError("Writers received different pages")
        yield dict(zip(replies.ARMS, rows, strict=True))


def seal(trial, visual, *signatures):
    src.bounds(8, False)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    b = attest(trial, visual)
    doc = dict(binding=b, arms=dict(zip(replies.ARMS, signatures, strict=True)))
    ledger = verify(doc)
    seen = set()
    for i, group in enumerate(calls(ledger), 1):
        row = group["guided"]
        assert row["uid"] not in seen
        seen.add(row["uid"])
        assert row["view"] == CONDITIONS[(i - 1) % 4] and row["slot"] == ((i - 1) // 4) % 2
        assert all((v["reply"] is None) == (row["failure"] is not None) for v in group.values())
    assert i == len(seen) == COUNT
    write(FREEZE, doc)
    print("terminal", sha(FREEZE), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        emit(*sys.argv[1:])
