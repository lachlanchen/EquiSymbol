"""Run the complete visual model on uncropped pages without the target file.

Each image observation records its actual boxes, optical decisions, model-facing
pictures and original crops. A primary query ends when its evidence strip exists.
Timing the optional spelling step continues the same clock.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import gc
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
import torch

from equisymbol.visual_language import VisualLanguage
from equisymbol.vision import PREDICT
from radial.stream_folio import Glyph
from research.answer_transfer import emit as large, sources
from research.answer_prediction import train
from research.glyph_context import transfer
from research.glyph_law.student import emit as writers
from research.visual_features import train as fit
from research.visual_anchors.grade import hash_cells
from research.emit_stream_glance import serialize
from research.observe_stream_crop_learning import numerical
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from . import reserve as r, requests as q, exposure

FILES = ("calls.gz", "clock.gz", "crops.zip", "answers.zip", "pages.zip")
CODE = sorted(
    set(
        (
            *transfer.CODE,
            *fit.CODE,
            "equisymbol/visual_features.py",
            "equisymbol/visual_language.py",
            "equisymbol/glyph_projection.py",
            "equisymbol/model.py",
            "equisymbol/continuation.py",
            "equisymbol/lines.py",
            "radial/ilm/small_pen.py",
            "radial/ilm/checkpoint.py",
            "research/emit_stream_glance.py",
            "research/glyph_law/student/emit.py",
            "research/visual_anchors/grade.py",
            "research/visual_reading/emit.py",
        )
    )
)


@dataclass(frozen=True)
class Study:
    tag: str
    public: Path
    private: Path
    names: tuple
    views: tuple

    @property
    def archive(self):
        return self.private / "uncut"

    @property
    def freeze(self):
        return self.public / "freeze.json"

    @property
    def count(self):
        return 256 if self.tag == "prior" else 512


STUDIES = {
    "prior": Study("prior", fit.PUBLIC, fit.PRIVATE, ("local", *fit.net.ARMS), ("clean",)),
    "new": Study("new", r.PUBLIC, r.PRIVATE, ("local", "joint"), r.VIEWS),
}


def model_files():
    reader = transfer.train.paths("shared")[1] / "weights.safetensors"
    pen = writers.engine.LOCAL / "guided" / "writer.safetensors"
    return reader, pen


def binding(study, *pins):
    if not __debug__:
        raise ValueError("Verification requires assertions")
    if study.tag == "prior":
        prior, pen, *fits = pins
        if sha(transfer.FREEZE) != prior or len(fits) != 3:
            raise ValueError("Require terminal visual reader and three line fits")
        history = read(transfer.FREEZE)
        b = history["bindings"]
        assert b == transfer.inputs(b["readers"], b["camera"])
        assert history["files"] == {k: sha(transfer.ARCHIVE / k) for k in transfer.FILES}
        assert sha(PREDICT[0]) == PREDICT[1]
        joint = fit.controls(fits)
        assert joint == fit.binding("joint", joint["truth"])
        truth = read(fit.target.OUT)["bindings"]
        selected = b["models"]["terminals"]["shared"]
        assert truth["reader"] == selected and truth["trial"] == b["models"]["trial"]
        reader_path, pen_path = model_files()
        reader = sha(reader_path)
        assert reader == joint["context"] == truth["weights"]
        writer = writers.validated("guided", pen)
        assert writer == sha(pen_path)
        cameras = {"local": PREDICT[1]}
        for arm in fit.net.ARMS:
            output, _ = fit.paths(arm)
            rec = read(output)
            assert rec["bindings"]["context"] == reader
            cameras[arm] = rec["weights"]
        return dict(
            study=study.tag,
            inputs=list(pins),
            cohort=large.COHORT,
            reader=reader,
            writer=writer,
            shared=selected,
            cameras=cameras,
            code={f: sha(f) for f in CODE},
        )
    previous, plan, check = pins
    proof = closed(STUDIES["prior"], previous)
    exposure.verify(check)
    stock = proof["bindings"]
    if sha(q.OUT) != plan or read(q.OUT)["bindings"] != q.binding():
        raise ValueError("Missing external request signature")
    return dict(
        study=study.tag,
        inputs=list(pins),
        cohort=q.SOURCE,
        reader=stock["reader"],
        writer=stock["writer"],
        shared=stock["shared"],
        cameras={k: stock["cameras"][k] for k in study.names},
        code={f: sha(f) for f in CODE},
    )


def closed(study, pin):
    if not __debug__ or sha(study.freeze) != pin:
        raise ValueError("Supply the external full-model digest")
    doc = read(study.freeze)
    b = doc["bindings"]
    assert b == binding(study, *b["inputs"])
    assert doc["files"] == {k: sha(study.archive / k) for k in FILES}
    return doc


def open_model(camera, spec, device):
    reader, writer = model_files()
    model = VisualLanguage.load(
        reader, spec["reader"], writer, spec["writer"], arm="shared", device=device
    )
    if camera != "local":
        model = model.with_features(fit.paths(camera)[1], spec["cameras"][camera])
    stats = model.inventory()
    assert stats["camera_file"] == spec["cameras"][camera] and stats["camera_mode"] == camera
    assert stats["locked"] and stats["arm"] == "shared"
    assert stats["reader_weights"] == spec["reader"] and stats["writer_weights"] == spec["writer"]
    assert stats["total"] == (20_732_233 if camera == "local" else 21_156_826)
    return model, stats


def enrollment(study):
    press = large.Press()
    if study.tag == "new":
        press.fonts = {k: r.Print(k) for k in r.FONTS}
        return press, r.inputs(q.SOURCE), q.images()
    records = sources.inputs(large.COHORT)
    signed = read(transfer.FREEZE)
    pages = list(load_rows(transfer.ARCHIVE / "rows.gz", signed["files"]["rows.gz"]))
    return press, records, [dict(id=item["id"], clean=item["raster"]) for item in pages]


def pages(study, directory):
    press, docs, photos = enrollment(study)
    seen = set()
    with ZipFile(directory / "pages.zip", "x", compression=ZIP_DEFLATED) as z:
        for doc, meta in zip(docs, photos, strict=True):
            assert doc["id"] == meta["id"]
            image, _ = press.fonts[doc["key"][:2]].print(doc["passage"])
            for view in study.views:
                image_file = large.png(image) if study.tag == "prior" else r.encode(image, view)
                assert large.put(z, seen, image_file) == meta[view]
    assert len(seen) == study.count * len(study.views)
    return press, docs, photos


def work(study, docs, photos, camera):
    counts = Counter()
    for j, (doc, meta) in enumerate(zip(docs, photos, strict=True)):
        timed = study.tag == "new" and counts[doc["key"]] < q.TAKE
        counts[doc["key"]] += 1
        views = (*study.views, "glyph") if camera == "local" and study.tag == "new" else study.views
        for slot, view, condition in product(range(2), views, large.ASK):
            yield dict(
                id=doc["id"],
                key=doc["key"],
                ordinal=j,
                slot=slot,
                condition=condition,
                camera=camera,
                format=view,
                clock=timed and condition == "aligned" and view != "glyph",
                raster=meta.get(view),
                question=sha256(doc["questions"][slot].encode()).hexdigest(),
            )
    assert counts == {k: study.count // 4 for k in r.NAMES}


def scan_record(scene, photo):
    if photo is None:
        return dict(n=len(scene), anonymized=hash_cells(scene.working.cells))
    boxes = large.boxes(scene)
    raw = Image.open(BytesIO(photo)).convert("RGBA")
    assert all(
        Glyph.from_image(raw.crop(box)) == g for box, g in zip(boxes, scene.original.cells, strict=True)
    )
    assert all(x.optical is None for x in scene.hits)
    return dict(
        n=len(scene),
        size=list(raw.size),
        boxes=boxes,
        original=hash_cells(scene.original.cells),
        anonymized=hash_cells(scene.working.cells),
        choices=[None if x.slot is None else int(x.slot) for x in scene.hits],
        confidence=[float(x.confidence) for x in scene.hits],
    )


def query(model, question, media, mode, device):
    """No page cache. Queue synchronization starts and closes both measured intervals."""
    large.time.sync(device)
    start = perf_counter_ns()
    scene = answer = failure = None
    qscene = model.prepare(question)
    try:
        scene = model.prepare(media)
    except ValueError as e:
        failure = "camera"
        reason = str(e)
    if scene is not None:
        if len(qscene) + len(scene) > 960:
            failure = "width"
            reason = "recovered length exceeds the registered window"
        else:
            answer = model.read(qscene, scene, mode=mode)
            assert answer.status == "quoted"
            evidence = answer.evidence
            visual = answer.visual
    large.time.sync(device)
    mark = perf_counter_ns()
    if answer is not None:
        spelling = answer.spelling()
        text = spelling.text
        holes = list(spelling.holes)
    large.time.sync(device)
    end = perf_counter_ns()
    result = dict(
        error=failure,
        reason=reason if failure else None,
        question=qscene.working.fingerprint,
        length=len(qscene),
    )
    if answer is not None:
        left = answer.reply.origin[0]["position"]
        right = left + len(visual)
        assert 0 <= left < right <= len(scene) and len(evidence) == len(visual) <= 96
        assert (
            visual.cells == scene.working.cells[left:right]
            and evidence.cells == scene.original.cells[left:right]
        )
        result.update(
            left=left,
            right=right,
            score=float(answer.reply.score),
            spelling=text,
            holes=holes,
            visible=visual.fingerprint,
            observed=evidence.fingerprint,
        )
    return (
        scene,
        result,
        (visual, evidence) if answer is not None else (),
        dict(physical=mark - start, ns=end - start),
    )


def collect(model, device, meta, d, press, archives, cache, prior):
    pictures, crops, answers, cutset, answer_set = archives
    lang = d["key"][:2]
    question = d["questions"][meta["slot"]]
    if prior:
        question = press.stream(question, lang)
    h = meta["raster"]
    raw = pictures.read(h) if h else None
    media = raw if h else press.stream(d["passage"], lang)
    scene, result, outputs, clock = query(model, question, media, meta["condition"], device)
    if outputs:
        for key, obj in zip(("visual", "evidence"), outputs, strict=True):
            result[key] = large.put(answers, answer_set, serialize(obj))
    if scene is not None:
        # Compression of the receipt is downstream of both timers. Verify every
        # repeated scan with the full list of boxes and both visual fingerprints.
        key = (h, meta["camera"], meta["id"])
        scan = scan_record(scene, raw)
        payload = json.dumps(scan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        tag = large.put(crops, cutset, payload)
        assert tag == cache.setdefault(key, tag)
        result["scan"] = tag
    return dict(**meta, **clock, reply=result)


def run(study, model, camera, device, press, docs, photos, archives, reset, log):
    rows = []
    cache = {}
    for i, meta in enumerate(work(study, docs, photos, camera), 1):
        doc = docs[meta["ordinal"]]
        row = collect(model, device, meta, doc, press, archives, cache, study.tag == "prior")
        rows.append(row)
        if i % 256 == 0:
            print("completed", camera, i, round(perf_counter() - reset, 1), flush=True)
    if study.tag == "new":
        for sweep, j in q.sweeps(rows):
            base = rows[j]
            meta = {k: v for k, v in base.items() if k not in ("ns", "physical", "reply")}
            item = collect(model, device, meta, docs[meta["ordinal"]], press, archives, cache, False)
            ok = base["reply"] == item["reply"]
            log.append(
                dict(
                    sweep=sweep,
                    camera=camera,
                    index=j,
                    verified=ok,
                    ns=item["ns"],
                    physical=item["physical"],
                    difference=None if ok else item["reply"],
                )
            )
    return rows


@torch.inference_mode()
def main(which, *pins):
    start = perf_counter()
    train.bounds(20, True)
    numerical()
    study = STUDIES[which]
    if study.freeze.exists() or study.archive.exists():
        raise FileExistsError("Preserve original readings")
    b = binding(study, *pins)
    study.private.mkdir(parents=True, exist_ok=True)
    with train.job(0.68) as owner, TemporaryDirectory(dir=study.private) as tmp:
        assert owner.world == 1
        device = owner.device
        before = train.energy(owner.gpus)
        folder = Path(tmp)
        press, docs, photos = pages(study, folder)
        metadata = {}
        rows = []
        timing = []
        register = None
        with ZipFile(folder / "pages.zip") as pictures, ZipFile(
            folder / "crops.zip", "x", compression=ZIP_DEFLATED
        ) as crops, ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED) as answers:
            archives = pictures, crops, answers, set(), set()
            for camera in study.names:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                clock = perf_counter()
                model, inventory = open_model(camera, b, device)
                torch.cuda.synchronize(device)
                load = perf_counter() - clock
                names = hash_cells(model.layer.eye.register)
                if register is None:
                    register = names
                assert names == register
                print("restored", camera, inventory["total"], load, flush=True)
                first = train.energy(owner.gpus)
                part = run(study, model, camera, device, press, docs, photos, archives, start, timing)
                last = train.energy(owner.gpus)
                info = train.guard(start)
                metadata[camera] = dict(
                    load=load,
                    inventory=inventory,
                    calls=len(part),
                    errors=dict(Counter(x["reply"]["error"] or "returned" for x in part)),
                    energy=[first, last],
                    peak=info["allocated"],
                    reserved=info["reserved"],
                )
                rows.extend(part)
                del model
        assert b == binding(study, *pins)
        assert len(rows) == (4096 if which == "prior" else 10240)
        assert len(timing) == (0 if which == "prior" else 1536)
        h = save_rows(folder / "calls.gz", rows)
        c = save_rows(folder / "clock.gz", timing)
        assert (
            list(load_rows(folder / "calls.gz", h)) == rows
            and list(load_rows(folder / "clock.gz", c)) == timing
        )
        costs = train.guard(start)
        proof = dict(
            bindings=b,
            models=metadata,
            register=register,
            calls=len(rows),
            timed=len(timing),
            files={k: sha(folder / k) for k in FILES},
            before=before,
            cost=costs,
        )
        folder.rename(study.archive)
        write(study.freeze, proof)
        print("released", which, proof["calls"], proof["timed"], sha(study.freeze), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
