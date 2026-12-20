"""Full factorial over the writer and instruction. Each invocation sees two images."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

import numpy as np
import torch

from equisymbol.visual_dialogue import prompt, network, ink, surface
from research.follow_ink import machine, generate, project
from research.visual_dialogue import responses
from research.visual_quote import read as quotation
from .study import (
    W,
    R,
    D,
    FILES,
    ARMS,
    CONDITIONS,
    c,
    inputs,
    start,
    seal,
    earlier,
    quote,
)


def prompt_for(tokenizer, planes, lang, short):
    turns = prompt.roles("", True, True)
    if short:
        turns[-1] += " " + project.ASK[lang].strip()
    ids = prompt.script(tokenizer, turns, [p.length for p in planes])
    return prompt.Prompt(tuple(ids), planes)


def address(req):
    return c.digest(np.asarray(req.ids, dtype="<i4").tobytes())


def visual(p):
    return dict(grid=list(p.grid), payload=c.digest(p.values.numpy().tobytes()))


def turns(docs, proc, controls):
    bykey = {d["key"]: d for d in docs}
    index = 0
    for i, doc in enumerate(docs):
        partner = bykey[doc["donor"]]
        image = project.picture_page(partner, False).image
        donor = prompt.Plane.prepare(proc, image, prompt.PAGE)
        other = ink.visual_hash(image)
        if doc["lang"] != partner["lang"] or other == controls[i * 2]["page"]:
            raise ValueError("Unchanged or cross-language donor")
        for m, _, ordinary in quotation.turns([doc], proc):
            if m["view"] != "photo":
                continue
            j = 2 * i + m["row"]
            m = dict(m, row=j)
            if any(controls[j][k] != x for k, x in m.items()):
                raise ValueError("Question differs from the frozen reader")
            for view in CONDITIONS:
                intact = view == "photo"
                planes = ordinary.planes if intact else (donor, ordinary.planes[1])
                signs = [visual(p) for p in planes]
                order = index % len(ARMS)
                index += 1
                for arm in ARMS[order:] + ARMS[:order]:
                    short = arm.endswith("_short")
                    q = prompt_for(proc.tokenizer, planes, m["lang"], short)
                    if intact and not short and q.ids != ordinary.ids:
                        raise ValueError("Altered original instruction")
                    yield (
                        dict(
                            row=j,
                            key=m["key"],
                            id=m["id"],
                            lang=m["lang"],
                            view=view,
                            arm=arm,
                            page=m["page"] if intact else other,
                            question=m["question"],
                            ids=address(q),
                            prefix=len(q.ids),
                            images=signs,
                            limit=earlier.LIMIT,
                        ),
                        q,
                    )


@torch.inference_mode()
def work(folder, proc, trunk, writer, docs, controls):
    rows = []
    seen = set()
    surface.partner()
    start = machine.now()
    with ZipFile(folder / FILES[1], "x") as z, (folder / FILES[2]).open("xb") as f:
        for meta, req in turns(docs, proc, controls):
            t = machine.now()
            route = writer.observe([req]) if meta["arm"].startswith("write") else None
            (y,) = network.generate(trunk, [req], route, limit=earlier.LIMIT)
            elapsed = machine.now() - t
            n = len(y.feedback)
            tr = route.traces([n])[0] if route is not None else None
            rows.append(
                dict(
                    **meta,
                    seconds=elapsed,
                    trace=generate.record(f, tr),
                    **responses.archive(z, seen, y),
                )
            )
            if len(rows) % 64 == 0:
                print(len(rows), len(seen), round(machine.now() - start, 2), flush=True)
    if len(rows) != 1616:
        raise ValueError("Wrong number of responses")
    c.rows(folder / FILES[0], rows)
    return dict(
        total=len(rows),
        packets=len(seen),
        decisions=sum(len(r["record"]["feedback"]) for r in rows),
        stops=Counter(r["record"]["stop"] for r in rows),
    )


def main(closure):
    tick = start("emit", gpu=True)
    if D.exists():
        raise FileExistsError(D)
    docs, src, controls, frozen = inputs(closure)
    if frozen["sources"] != src["earlier"]:
        raise ValueError("Different MLQA cohorts")
    fit = generate.matched(*frozen["weights"])
    W.mkdir(exist_ok=True, parents=True)
    usage = {}
    with TemporaryDirectory(dir=W) as tmp:
        folder = Path(tmp) / "emissions"
        folder.mkdir()
        with machine.restore(usage) as trunk:
            before = machine.now()
            writer = generate.restore(trunk, "write", fit)
            proc = project.processor()
            added = machine.now() - before
            counts = work(folder, proc, trunk, writer, docs, controls)
        files = {k: c.sha(folder / k) for k in FILES}
        folder.rename(D)
    seal(
        "emit",
        tick,
        dict(
            hardware=usage,
            install_s=added,
            closure=closure,
            weights=fit[0]["weights"],
            files=files,
            **counts,
        ),
        [
            R / "emit.py",
            quote.R / "read.py",
            quote.R / "closure.py",
            earlier.R / "generate.py",
            earlier.R / "project.py",
            c.R / "responses.py",
            *machine.FILES,
        ],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
