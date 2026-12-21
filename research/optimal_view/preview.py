"""Admit full-image controls without examining a validation answer."""

from __future__ import annotations

from io import BytesIO
from itertools import islice
import sys
from zipfile import ZipFile

import torch
from research.reading_field import study as d, material
from research.reading_field.study import c, model as f
from research.visual_dialogue import responses

from . import bench as b
from .survey import OUT


def screen(proc, rows):
    maxima = {"variable": 0, "full1280": 0, "full2560": 0}
    for row in rows:
        ids = f.prompt.script(proc.tokenizer, [None, f.ROLE + row["question"]], [1])
        maxima["full1280"] = max(maxima["full1280"], len(ids) + 1279)
        maxima["full2560"] = max(maxima["full2560"], len(ids) + 2559)
        ids = f.prompt.script(
            proc.tokenizer, [None, None, f.ROLE + row["question"]], [f.OVERVIEW, f.ZOOM]
        )
        maxima["variable"] = max(maxima["variable"], len(ids))
    if max(maxima["variable"], maxima["full1280"]) > f.prompt.MAX_PREFIX:
        raise ValueError("Basic budget infeasible")
    return maxima


def run(fit_pin, protocol, proof):
    tick = b.start("preview", True)
    c.check(OUT / "protocol.md", protocol)
    r = c.read(OUT / "proof.json", proof)
    for path, values in r["modules"].items():
        c.check(path, values["source"])
    fit = b.trained(fit_pin)
    bound = b.binding()
    book = material.roster(fit["data"], "transfer")
    assert len(book) == d.TEST_COUNT
    archive = BytesIO()
    state, peaks = {}, {}
    samples = []
    omitted = None
    modes = list(b.model.CONDITIONS)
    known = set()
    with d.restore("8b", state) as (net, proc), ZipFile(archive, "w") as z:
        field = b.table(fit, net.device)
        maxima = screen(proc, book)
        if maxima["full2560"] > f.prompt.MAX_PREFIX:
            modes.remove("full2560")
            omitted = "prompt bound"
        for i, (item, raw) in enumerate(
            islice(material.originals(fit["data"], "train"), 3)
        ):
            page = material.picture(raw)
            arms = {}
            for mode in b.order(i, modes):
                try:
                    result = b.call(
                        net, proc, field, page, item["question"], mode, z, known, peaks
                    )
                except torch.cuda.OutOfMemoryError:
                    if mode != "full2560":
                        raise
                    omitted = "CUDA out of memory"
                    modes.remove(mode)
                    torch.cuda.empty_cache()
                    continue
                arms[mode] = result
                print(
                    "verified",
                    i,
                    mode,
                    result["prefix"],
                    result["allocated_peak"],
                    flush=True,
                )
            samples.append((item["encoded"], arms))
    b.final_peaks(state, peaks)
    check = set()
    cases = []
    with ZipFile(archive, "r") as z:
        for page, arms in samples:
            public = {}
            for key, value in arms.items():
                output = value["output"]
                responses.replay(z, output, check)
                fields = {
                    k: v for k, v in value.items() if k not in ("region", "output")
                }
                public[key] = fields | dict(
                    packet=output["packet"], decisions=len(output["record"]["feedback"])
                )
                source = value["region"]
                if source is not None:
                    assert key == "variable"
                    check.add(source["packet"])
                    assert (
                        c.digest(z.read(source["packet"] + ".eqg")) == source["packet"]
                    )
                    public[key]["selected"] = {
                        k: v for k, v in source.items() if k != "probability"
                    }
            assert set(modes) <= set(arms)
            cases.append(dict(encoded=page, arms=public))
    assert check == known and len(cases) == 3
    b.publish(
        "preview",
        tick,
        dict(
            data=fit["data"],
            fit=fit_pin,
            protocol=protocol,
            proof=proof,
            modes=modes,
            omission=omitted,
            max_prefix_bounds=maxima,
            state=state,
            probes=cases,
        ),
        bound,
        d.E / "fit-8b.json",
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
