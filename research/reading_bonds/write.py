"""Issue native replies on the sealed photographic sites. No word or gold inputs."""

from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio, png
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from equisymbol.document_eye import bonds, connected, runtime, overlap
from research.document_eye import evidence, raw
from research.page_vision import write as pv

from . import study as s, learn
from .study import c, z, photos, ENERGY

VIEWS = (*s.ARMS, "other_q", "other_p")
MODES = (*VIEWS, "broken", "mode", "field", "predict")


def album(name):
    return name + ".zip"


def table(name):
    return name + ".jsonl.gz"


def contract():
    return [
        s.R / "write.py",
        s.path("preflight"),
        *(s.path(k) for k in s.ARMS),
        *s.training(),
        photos.path("write"),
        photos.path("seal"),
        photos.R / "seal.py",
        *pv.contract(),
        z.R / "raw.py",
        s.S / "runtime.py",
        s.S / "answer.py",
    ]


def original(pin):
    stamp = photos.record("seal", pin)
    assert stamp["verified"] and stamp["reservation"] == s.ROSTER
    d = photos.record("write", stamp["write"])
    assert d["files"] == stamp["files"] and d["reservation"] == s.ROSTER
    roster, panels = photos.units(s.ROSTER)
    assert list(panels) == list(s.SETS)
    pkg = z.read("package", roster["package"])
    spec, _, _ = runtime.load_spec(z.W, pkg["files"][runtime.NAME])
    return d, roster, panels, spec["labels"]


@dataclass
class Page:
    index: int
    data: dict
    image: object
    stem: dict


def inputs(original, panel, units, path):
    rows = list(photos.rows(original, pv.ledger(panel)))
    assert len(units) == len(rows) > 1
    with ZipFile(photos.file(original, pv.photos(panel))) as stored, ZipFile(
        path
    ) as photo:

        def opened(i):
            ref, earlier = units[i], rows[i]
            data, d = evidence.load(stored, i)
            assert earlier["source"] == ref["sha"] and earlier["question"] == ref["ink"]
            assert earlier["index"] == ref["index"] == i and earlier["arrays"] == d
            page = raw.decode(photos.previous.pixel(photo, ref))
            assert list(page.size) == ref["size"] and page.mode == "RGB"
            return Page(i, data, page, earlier)

        first = current = opened(0)
        for i in range(len(units)):
            nxt = first if i + 1 == len(units) else opened(i + 1)
            yield current, nxt
            current = nxt


def material(src, mode, target, sites, labels, out):
    meta = target.data
    frames = meta["frames"][sites].tolist()
    files = {}
    loc = []
    g = (
        Folio(
            tuple(Glyph.from_image(target.image.crop(tuple(rect))) for rect in frames)
        )
        if len(sites)
        else None
    )
    if g is not None:
        packet = Carrier.make(lexicon(), g).payload
        board, loc = print_run.proof(g)
        show = png(board)
        runtime.verify(packet, show, loc, g)
        for suffix, data in (("eqg", packet), ("png", show)):
            k = f"{src}/{mode}.{suffix}"
            out.writestr(ZipInfo(k), data)
            files[k] = c.digest(data)
    return dict(
        sites=sites,
        stop="complete"
        if g is not None
        else ("empty" if len(meta["mark"]) else "no_marks"),
        page=target.index,
        frames=frames,
        locations=[list(v) for v in loc],
        files=files,
        readings={
            key: pv.letters(labels, meta[key], sites) for key in ("mark", "predict")
        },
    )


class Clock:
    def __init__(self):
        self.times = defaultdict(list)

    def call(self, key, fn, *args, **kwargs):
        start = perf_counter()
        result = fn(*args, **kwargs)
        self.times[key].append(perf_counter() - start)
        return result

    def record(self):
        return {
            k: dict(
                n=len(v),
                seconds=float(sum(v)),
                median=float(np.median(v)),
                p95=float(np.percentile(v, 95)),
            )
            for k, v in self.times.items()
        }


def solve(kind, matrix):
    law = connected.law(matrix, break_links=kind == "broken")
    if kind == "mode":
        return law.mode().tolist(), None
    if kind == "field":
        values = matrix.astype(np.float64)
        return overlap.select(values[:, 0:1] * values[:, 1:-1]).positions.tolist(), None
    action = law.choose()
    return action.sites.tolist(), dict(
        visited=list(action.tested),
        pruned=action.pruned,
        gap=action.closest,
        reward=action.reward,
    )


def collect(pair, models, name, rec, data, labels, out, rows):
    watch = Clock()
    for src, donor in inputs(rec, name, *data):
        i = src.index
        fields = {}
        attempts = {}
        for key in MODES:
            target = donor if key == "other_p" else src
            question = donor if key == "other_q" else src
            if key in VIEWS:
                net = models["independent" if key == "independent" else "coupled"]
                x, y = target.data["mark"], question.data["ask"]
                fields[key] = (
                    watch.call("body_" + key, connected.read, net, x, y)
                    if len(x) and len(y)
                    else np.empty((0, 2 + overlap.DIM), "<f4")
                )
            k = key if key in VIEWS else "coupled"
            if key == "predict":
                sites = src.stem["delivered"]["mark"]["sites"]
                decision = None
            elif len(fields[k]):
                sites, decision = watch.call("choose_" + key, solve, key, fields[k])
            else:
                sites, decision = [], None
            assert sites == sorted(set(sites))
            item = watch.call(
                "issue_" + key, material, i, key, target, sites, labels, out
            )
            if key == "predict":
                assert item["readings"]["mark"] == src.stem["readings"]["page"]
                assert item["readings"]["predict"] == src.stem["readings"]["predict"]
            attempts[key] = dict(item, decision=decision, question=question.index)
        sha = evidence.store(out, i, fields)
        rows.append(
            dict(
                index=i,
                arrays=sha,
                source=src.stem["source"],
                ink=src.stem["question"],
                outputs=attempts,
            )
        )
        if i % 32 == 31 or i + 1 == len(data[0]):
            print(name, i + 1, round(perf_counter() - pair, 2), flush=True)
    return watch.record()


@torch.inference_mode()
def main(seal, first, second):
    t, b = s.start("write", *contract(), gpu=True)
    pins = dict(zip(s.ARMS, [first, second], strict=True))
    fit = {k: s.read(k, v) for k, v in pins.items()}
    assert fit["coupled"]["control"] == first
    assert all(
        fit["independent"][k] == fit["coupled"][k]
        for k in (
            "steps",
            "start",
            "initial",
            "ready",
            "groups",
            "mask_final",
            "epochs",
            "probes",
        )
    )
    rec, roster, panels, labels = original(seal)
    assert (
        rec["reservation"] == s.ROSTER
        and roster["streams"] == fit["coupled"]["streams"]
    )
    before = ENERGY.energy()
    start = perf_counter()
    bonds.kernel()
    models = {k: learn.restored(v) for k, v in fit.items()}
    setup = perf_counter() - start
    reports = {}
    files = {}
    for name, data in panels.items():
        rows = []

        def save(f, name=name, data=data, rows=rows):
            with ZipFile(f, "w") as out:
                reports[name] = collect(
                    start, models, name, rec, data, labels, out, rows
                )

        files[album(name)] = c.install(s.W / album(name), save)
        files[table(name)] = c.rows(s.W / table(name), rows)
        assert len(rows) == len(data[0])
    board = ENERGY.measure(before)
    s.finish(
        "write",
        t,
        b,
        seal=seal,
        reservation=s.ROSTER,
        pins=pins,
        clock=reports,
        setup=setup,
        peak=torch.cuda.max_memory_allocated(),
        board=board,
        files=files,
        modes=MODES,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
