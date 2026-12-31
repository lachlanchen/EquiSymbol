"""One optical pass. Both fitted laws receive the same observed tensor fields."""

from collections import Counter
from dataclasses import asdict
from functools import lru_cache
import gc
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from equisymbol import responsive_page as live, number_places as g
from research.paragraph_arithmetic import emit as base, panel
from research.bilingual_desk import panel as questions, study as desk
from . import calibrate as cal, study as s
from .study import calc, c

PANEL = "7acc8e2b6f1f938402561d206ed60d69791cba9971f12557ab15b1d079382a9e"
DATA = "decisions.gz"
IMAGES = "ink.zip"


def dependencies():
    return [
        *cal.dependencies(),
        *base.dependencies(),
        desk.R / "study.py",
        desk.R / "panel.py",
        desk.path("panel"),
        s.R / "emit.py",
        s.path("calibration"),
        calc.R / "panel.py",
        "equisymbol/mark_sheet.py",
    ]


def panels():
    first = calc.read("panel", s.ARITHMETIC)
    assert first["fits"]["places"] == s.PLACES and first["pictures"]["n"] == 383
    for k in first["files"]:
        calc.file(first, k)
    second = desk.read("panel", PANEL)
    assert second["n"] == 504
    for k in second["files"]:
        desk.file(second, k)
    return first, second


def photos(first, second):
    with ZipFile(calc.file(first, "dev/media.zip")) as incoming:

        def image(k):
            if k is None:
                return None
            raw = incoming.read(k)
            assert c.digest(raw) == k
            return raw

        for row in calc.rows(first, "dev/pictures.gz"):
            for v, col in (("pictured", "page"), ("moved", "donor")):
                meta = dict(
                    corpus="drop",
                    view=v,
                    i=row["i"],
                    id=row["id"],
                    group=row["key"],
                    page=row[col],
                    prompt=row["question"],
                )
                yield meta, image(meta["page"]), image(meta["prompt"])
    for r, view, p, q in questions.inputs(second):
        if view == "typed":
            continue
        im = r["page" if view == "pictured" else "donor"]
        assert c.digest(p) == im and (q is None or c.digest(q) == r["picture"])
        yield (
            dict(
                corpus=r["language"],
                view=view,
                i=r["i"],
                id=r["id"],
                group=r["group"],
                page=im,
                prompt=r["picture"],
            ),
            p,
            q,
        )


class Recorder:
    def __init__(self, archive):
        self.cache = {}
        self.images = panel.Images(archive)

    def record(self, decision, distribution, answer):
        data = np.concatenate([np.asarray(w).ravel() for w in distribution.weights])
        return dict(
            gate=decision.as_dict(),
            best=asdict(decision.best),
            weights=self.images.add(data.astype("<f8").tobytes()),
            at=distribution.at,
            quote=distribution.quote_mass,
            branches=list(map(float, distribution.branches)),
            response=(
                base.record(self.images, self.cache, answer)
                if answer is not None
                else None
            ),
        )

    def mark(self, points):
        return [[z.start, z.stop, z.value] for z in points]


def typed(data, reader, archive):
    study = base.a.Lesson(calc.W / "dev")
    steps = study.plan(0)
    source = list(calc.rows(data, "dev/inputs.gz"))
    assert len(source) == 9536
    rows = [None] * len(source)
    tic = perf_counter()
    for j, batch in enumerate(steps):
        args, (_, amounts, targets) = study.packet(batch)
        assert (targets == base.a.course.LABEL).all()
        predictions = [live.forecasts(reader[k].model(*args), args[2]) for k in s.ARMS]
        for i, y, *modes in zip(
            batch.documents, amounts.cpu().tolist(), *predictions, strict=True
        ):
            r = source[i]
            page = r["passage"]
            n, q = len(page), len(r["question"])
            slots = list(g.scan(g.spelling(page)))[: g.MAXIMUM]
            assert [p.value for p in slots] == y[: len(slots)]
            parts = {}
            for k, (raw, odds, script) in zip(s.ARMS, modes, strict=True):
                engine = reader[k]
                sheet = base.Sheet(page, base.lexicon().alphabet)
                assert len(raw[-1][1]) == len(slots)
                d = live.visual.distribution(q, n, raw)
                choice = live.decide(d, y[: len(slots)], odds, script, engine.cuts)
                reply = (
                    None
                    if choice.declined
                    else live.visual.answer(sheet, slots, d, engine.pen)
                )
                parts[k] = archive.record(choice, d, reply)
            assert rows[i] is None
            rows[i] = dict(
                corpus="drop",
                i=int(i),
                id=r["id"],
                group=r["key"],
                view="typed",
                points=archive.mark(slots),
                parts=parts,
                length=n,
                prompt_length=q,
            )
        if j % 128 == 0:
            print("typed", j, len(steps), round(perf_counter() - tic, 3), flush=True)
    assert all(rows)
    return rows


def photograph(a, b, readers, archive):
    engine = readers[s.ARMS[0]]

    @lru_cache(maxsize=4)
    def opened(p):
        return engine.open(p)

    @lru_cache(maxsize=2)
    def query(q):
        return engine.question(q)[0]

    out = []
    start = perf_counter()
    for j, (meta, p, q) in enumerate(photos(a, b)):
        out.append(meta)
        if j % 64 == 0:
            print("pictured", j, 1774, round(perf_counter() - start, 2), flush=True)
        if p is None or q is None:
            meta["error"] = "typeface"
            continue
        try:
            original = opened(p)
            observation = original.observe(query(q))
        except ValueError as err:
            meta.update(error="camera", reason=str(err))
            continue
        plan = engine.fields(observation)
        values = {}
        for k, r in readers.items():
            reply = r.inspect(observation, plan)
            values[k] = archive.record(reply.decision, reply.conditional, reply.answer)
        meta.update(
            points=archive.mark(plan[0]),
            parts=values,
            length=original.n,
            prompt_length=len(observation.question),
            keys=c.digest(np.asarray(observation.keys, dtype="<u2").tobytes()),
        )
    cache = opened.cache_info()._asdict()
    saved = query.cache_info()._asdict()
    opened.cache_clear()
    query.cache_clear()
    return out, dict(pages=cache, questions=saved)


@torch.inference_mode()
def main(pin):
    assert __debug__
    t, b = s.begin("read", *dependencies(), gpu=True)
    board = s.energy.energy()
    torch.set_float32_matmul_precision("highest")
    caldata = s.read("calibration", pin)
    assert caldata["verified"]
    a, h = panels()
    since = perf_counter()
    readers = {}
    optical = set()
    for k in s.ARMS:
        fit = s.read(k, caldata["fits"][k])
        name = k + ".json"
        index = s.file(caldata, name)
        digest = caldata["files"][name]
        desc, _ = live.assets(index, digest)
        assert desc["cuts"] == caldata["scales"][k]["cuts"] and desc["policy"] == k
        optical.add(
            tuple(
                sorted(
                    (n, desc["files"][v]["sha256"])
                    for n, v in desc["parts"].items()
                    if n != "state"
                )
            )
        )
        reader = live.Reader.load(index, pin=digest, device="cuda")
        assert cal.fit.old.signature(reader.model) == fit["terminal"]
        readers[k] = reader
    assert len(optical) == 1
    torch.cuda.synchronize()
    start = perf_counter()
    with TemporaryDirectory(dir=s.W) as z:
        root = Path(z)
        with ZipFile(root / IMAGES, "x", allowZip64=True) as output:
            recorder = Recorder(output)
            printed = typed(a, readers, recorder)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            second = perf_counter()
            photoset, caches = photograph(a, h, readers, recorder)
            torch.cuda.synchronize()
            end = perf_counter()
            blobs = len(recorder.images.stored)
        assert len(photoset) == 1774 and len(printed) == 9536
        files = {
            DATA: c.rows(root / DATA, [*printed, *photoset]),
            IMAGES: c.sha(root / IMAGES),
        }
        for k in files:
            assert not (s.W / k).exists()
            os.rename(root / k, s.W / k)
    s.finish(
        "read",
        t,
        b,
        board=board,
        calibration=pin,
        verified=True,
        drop=s.ARITHMETIC,
        bilingual=PANEL,
        fits=caldata["fits"],
        source_views=len(printed) + len(photoset),
        files=files,
        images=blobs,
        load_s=start - since,
        typed_s=second - start,
        pictures_s=end - second,
        cache=caches,
        coverage=dict(Counter(v.get("error", "ok") for v in photoset)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
