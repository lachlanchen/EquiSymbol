"""Return both orders, ordinary answers, controls and all intermediate page pixels."""

from contextlib import ExitStack
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import torch
from equisymbol.illustrated_reader import Illustrated
from research.glyph_law.inputs import bounds
from research.one_field.common import device_cost
from research.question_change import paths as d
from research.visual_boundaries import emit as e
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import sha, write
from . import release as r, mixed as m, course as c

PANELS = ("mixed", *e.PANELS)
OUT = m.PUBLIC / "freeze.json"
DEST = m.HOME / "captures"


class WithBoxes(Illustrated):
    recent = None

    def proposals(self, png):
        result = super().proposals(png)
        self.recent = [dict(rect=list(g.rect), confidence=g.score, column=g.column) for g in result[-1]]
        return result


def bind(pin):
    v = r.verify(pin)
    h = e.verify(r.PRIOR)["bindings"]
    assert h["language"] == v["bindings"]["reference"]
    return dict(release=pin, panels=h, mixed=c.MIXED, previous=r.PRIOR, code=sha(__file__))


def restore(name, record, device):
    if name == "reference":
        rel = e.release.verify(record["bindings"]["reference"])
        core = e.release.load("contract", rel, device)
        net = WithBoxes(core, *e.t.restore(r.CAMERA, device))
    else:
        net = WithBoxes.load(r.header(name), record["sizes"][name]["manifest"], device=device)
    return net


def verify(pin):
    q = d.read(OUT, pin)
    assert q["bindings"] == bind(q["bindings"]["release"]) and list(q["panels"]) == list(PANELS)
    for k in PANELS:
        n = q["counts"][k]
        assert tuple(q["panels"][k]) == r.ALL
        for name, item in q["panels"][k].items():
            assert sum(item["outcomes"].values()) == 4 * n and item["cost"]["n"] == n
            for f in e.NAMES:
                d.check(DEST / k / name / f, item["files"][f])
    return q


def main(pin):
    start = perf_counter()
    bounds(20, True)
    if OUT.exists() or DEST.exists():
        raise FileExistsError("Preserve returns")
    b = bind(pin)
    rel = d.read(r.OUT, pin)
    prompts = {"mixed": (m.PHOTOS, list(m.inputs(c.MIXED))), **e.documents(b["panels"])}
    counts = {k: len(v[1]) for k, v in prompts.items()}
    assert counts == dict(mixed=1280, additional=768, reused=768, ordinary=770)
    with job(0.73) as worker, TemporaryDirectory(
        dir=m.HOME
    ) as tmp, torch.inference_mode(), ExitStack() as stack:
        assert worker.world == 1
        begin = energy(worker.gpus)
        dest = Path(tmp) / "captures"
        books = {k: stack.enter_context(ZipFile(v[0])) for k, v in prompts.items()}
        panels = {k: {} for k in PANELS}
        for name in r.ALL:
            model = restore(name, rel, worker.device)
            for k in PANELS:
                panels[k][name] = e.capture(model, name, k, dest, books[k], prompts[k][1], start)
            del model
            torch.cuda.empty_cache()
        cost = device_cost(start, 7200)
        dest.rename(DEST)
        write(
            OUT,
            dict(
                bindings=b,
                panels=panels,
                counts=counts,
                cost=cost,
                before=begin,
                after=energy(worker.gpus),
                unit=os.environ["INVOCATION_ID"],
            ),
        )
        print("sealed", cost, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
