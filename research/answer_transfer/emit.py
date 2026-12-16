"""Ask new questions on unseen text or a whole page before loading the answer file."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED

import torch
import numpy as np
from PIL import Image

from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon
from equisymbol.vision import PREDICT, VisualInput
from equisymbol.answering import AnswerPipeline
from research.answer_prediction import emit as old, train, time
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from . import sources
from .printer import Typesetter

SOURCE = sources.OUT
OUT = sources.PUBLIC / "freeze.json"
STORE = sources.PRIVATE / "outputs"
COHORT = "1a8558fffb418785b6c769b00dcc67b6bc6136e33539dc83d6348161017486bd"
ARCHIVE = ("pages.zip", "answers.zip", "rows.gz")
ARMS = time.ARMS
VIEWS = ("glyph", "image")
ASK = ("aligned", "erased")
CODE = sorted(
    set(
        (
            *old.CODE,
            "equisymbol/answering.py",
            "equisymbol/scene.py",
            "equisymbol/pipeline.py",
            "equisymbol/vision.py",
            "equisymbol/lines.py",
            "radial/ilm/line_net.py",
            "radial/ilm/line_geometry.py",
            "radial/ilm/line_boxes.py",
            "radial/ilm/paper.py",
            "radial/ilm/workbench.py",
            "radial/ilm/language.py",
            "radial/ilm/tokens.py",
            "radial/continuous_page.py",
            "radial/stream_scroll.py",
            "research/answer_transfer/emit.py",
            "research/answer_prediction/time.py",
        )
    )
)


class Press:
    def __init__(self):
        self.case = lexicon().alphabet.spelling
        self.fonts = {k: Typesetter(k) for k in ("en", "zh")}

    @lru_cache(maxsize=24000)
    def mark(self, char, lang):
        if char in self.case.tiles.table:
            return self.case.cell(char).anonymous()
        page, _ = self.fonts[lang].print(char)
        box = Image.eval(page, lambda v: 255 - v).getbbox()
        if box is None:
            return self.case.cell(" ").anonymous()
        return Glyph.from_image(page.crop(box))

    def stream(self, s, lang):
        return Folio(tuple(self.mark(c, lang) for c in s))

    def item(self, record):
        key = record["key"][:2]
        tape = self.stream(record["passage"], key)
        qs = [self.stream(s, key) for s in record["questions"]]
        raster, layout = self.fonts[key].print(record["passage"])
        assert len(tape) == len(layout) and all(len(tape) + len(q) <= 960 for q in qs)
        return tape, qs, raster, layout


def put(archive, seen, payload):
    digest = sha256(payload).hexdigest()
    if digest not in seen:
        archive.writestr(digest, payload)
        seen.add(digest)
    return digest


def png(image):
    file = BytesIO()
    image.save(file, format="PNG", compress_level=4)
    return file.getvalue()


def boxes(scene):
    out = []
    for part in scene.original.doc.index:
        out.extend(part["boxes"])
    assert len(out) == len(scene)
    return [list(map(int, r)) for r in out]


def binding(cohort, freeze):
    if not __debug__ or cohort != COHORT or sha(SOURCE) != cohort or sha(old.FREEZE) != freeze:
        raise ValueError("Need original cohort and independently sealed readers")
    related = read(old.FREEZE)["bindings"]
    assert related == old.bindings(related["trial"], related["terminals"].values())
    assert sha(old.prior.FREEZE) == old.PREVIOUS and sha(PREDICT[0]) == PREDICT[1]
    return dict(
        cohort=cohort, earlier=freeze, models=related, camera=PREDICT[1], code={k: sha(k) for k in CODE}
    )


def observation(layer, raw, device):
    time.sync(device)
    start = perf_counter_ns()
    try:
        obj = layer.prepare(raw)
        working = obj.working
        observed = obj.original
        assert len(working) == len(observed)
        error = None
    except ValueError as e:
        obj = None
        error = str(e)
    time.sync(device)
    elapsed = perf_counter_ns() - start
    if obj is None:
        return obj, dict(ns=elapsed, error=error, visible=0)
    return obj, dict(
        ns=elapsed,
        error=None,
        visible=len(obj),
        boxes=boxes(obj),
        unknown=sum(h.slot is None for h in obj.hits),
    )


def reading(net, question, scene, condition, device):
    if scene is None:
        return dict(error="camera")
    if len(question) + len(scene) > 960:
        return dict(error="width")
    time.sync(device)
    start = perf_counter_ns()
    result = net.read(question, scene, mode=condition)
    visual = result.visual
    raw = result.evidence
    time.sync(device)
    elapsed = perf_counter_ns() - start
    assert result.status == "quoted"
    i = result.reply.origin[0]["position"]
    j = i + len(raw)
    assert visual.cells == scene.working.cells[i:j] and raw.cells == scene.original.cells[i:j]
    return dict(
        ns=elapsed,
        left=i,
        right=j,
        visible=visual.fingerprint,
        observed=raw.fingerprint,
        data=old.prior.base.serialize(raw),
        score=result.reply.score,
    )


def page(models, record, press, layer, device, archive):
    pages, files, answers, seen = archive
    typed, questions, image, _ = press.item(record)
    source = png(image)
    typed_source = layer.prepare(typed)
    q = [layer.prepare(mark) for mark in questions]
    im, details = observation(layer, source, device)
    if im is not None:
        check = image.convert("RGBA")
        assert all(
            Glyph.from_image(check.crop(b)) == mark
            for b, mark in zip(details["boxes"], im.original.cells, strict=True)
        )
    header = dict(
        key=record["key"],
        id=record["id"],
        typed=typed.fingerprint,
        questions=[s.fingerprint for s in questions],
        raster=put(pages, files, source),
        image=details,
    )
    rows = []
    for view, scene in zip(VIEWS, (typed_source, im), strict=True):
        for slot, query in enumerate(q):
            for condition in ASK:
                row = dict(view=view, slot=slot, question=condition, arms={})
                for name in ARMS:
                    result = reading(models[name], query, scene, condition, device)
                    if "data" in result:
                        result["rgba"] = put(answers, seen, result.pop("data"))
                    row["arms"][name] = result
                rows.append(row)
    return dict(**header, records=rows)


def closed(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("External signature required")
    info = read(OUT)
    b = info["bindings"]
    assert b == binding(b["cohort"], b["earlier"])
    assert info["files"] == {k: sha(STORE / k) for k in ARCHIVE}
    assert info["returns"] == info["pages"] * 2 * len(VIEWS) * len(ARMS) * len(ASK)
    return info, list(load_rows(STORE / "rows.gz", info["files"]["rows.gz"]))


@torch.inference_mode()
def main(cohort, freeze):
    t = perf_counter()
    if OUT.exists() or STORE.exists():
        raise FileExistsError(OUT)
    train.bounds(20, True)
    old.prior.base.previous.fit.data.lens.numerical()
    b = binding(cohort, freeze)
    records = sources.inputs(cohort)
    with train.job(0.64) as run, TemporaryDirectory(dir=sources.PRIVATE) as tmp:
        assert run.world == 1
        before = train.energy(run.gpus)
        nets, loads = time.load(run.device, b["models"])
        layer = VisualInput(device=run.device, match=False)
        sensor = layer.eye.net
        sensor_parameters = sum(p.numel() for p in sensor.parameters())
        assert sensor_parameters == 247220
        models = {k: AnswerPipeline(net, layer=layer, device=run.device) for k, net in nets.items()}
        press = Press()
        folder = Path(tmp)
        data = []
        with ZipFile(folder / "pages.zip", "x", compression=ZIP_DEFLATED) as pages, ZipFile(
            folder / "answers.zip", "x", compression=ZIP_DEFLATED
        ) as answers:
            archives = pages, set(), answers, set()
            for i, item in enumerate(records, 1):
                data.append(page(models, item, press, layer, run.device, archives))
                if i % 16 == 0:
                    print("transfer", i, round(perf_counter() - t, 2), flush=True)
        ns = sum(x["image"]["ns"] for x in data)
        counts = Counter(
            x.get("error", "response") for d in data for r in d["records"] for x in r["arms"].values()
        )
        assert counts.total() == len(records) * 40
        h = save_rows(folder / "rows.gz", data)
        assert len(list(load_rows(folder / "rows.gz", h))) == len(data)
        assert binding(cohort, freeze) == b
        doc = dict(
            bindings=b,
            pages=len(records),
            returns=counts.total(),
            cases=counts,
            loads=loads,
            camera_parameters=sensor_parameters,
            camera_ms=ns / 1e6,
            camera_median_ms=float(np.median([d["image"]["ns"] for d in data])) / 1e6,
            files={k: sha(folder / k) for k in ARCHIVE},
            board=[before, train.energy(run.gpus)],
            cost=train.guard(t),
        )
        folder.rename(STORE)
        write(OUT, doc)
        print(sha(OUT), doc["pages"], counts, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
