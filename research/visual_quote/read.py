"""One unpadded visual read per request. Capture independent quotations without generating words."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
import sys

import numpy as np
import torch
from safetensors.torch import load

from radial.stream_folio import png
from equisymbol.visual_dialogue import ink, network, prompt, visual_quote as v
from research.follow_ink import machine as m, project, sources
from .study import E, R, M, W, ARMS, VIEWS, PANELS, previous, start, publish, receipt, c

ROOT = W / "predictions"
FILES = ("decisions.jsonl.gz", "weights.f32", "pixels.zip")


def roster(fit):
    src = receipt("sources", fit["sources"])
    orig = previous.receipt("sources", src["earlier"])
    if orig["fonts"] != sources.atlas():
        raise ValueError("Font changed")
    earlier = project.material(orig, "panel")
    further = list(c.consume(W / "panel.jsonl.gz", src["private"]["panel"]))
    for rows, meta, size in (
        (earlier, orig["exams"], 338),
        (further, src["cases"], 101),
    ):
        if (
            len(rows) != size
            or [
                sources.describe(d) | ({"donor": d["donor"]} if rows is earlier else {})
                for d in rows
            ]
            != meta
        ):
            raise ValueError("Changed evaluation panels")
        if any(set(q) != {"ask", "id"} for d in rows for q in d["questions"]):
            raise ValueError("Targets in prompt")
    return dict(earlier=earlier, further=further)


def turns(rows, proc):
    for i, doc in enumerate(rows):
        sheet = project.picture_page(doc, False).image.convert("RGB")
        page = prompt.Plane.prepare(proc, sheet, prompt.PAGE)
        h = ink.visual_hash(sheet)
        for j, q in enumerate(doc["questions"]):
            ask = project.picture_question(doc, q, False).image
            photo = prompt.Plane.prepare(proc, ask, prompt.ASK)
            for mode in VIEWS:
                pictured = mode == "photo"
                planes = (page, photo) if pictured else (page,)
                pieces = prompt.roles(q["ask"], True, pictured)
                ids = prompt.script(proc.tokenizer, pieces, [p.length for p in planes])
                task = prompt.Prompt(tuple(ids), planes)
                meta = dict(
                    lang=doc["lang"],
                    key=doc["key"],
                    id=q["id"],
                    row=i * 2 + j,
                    view=mode,
                    page=h,
                    question=ink.visual_hash(ask) if pictured else c.digest(q["ask"]),
                    grid=list(v.grid(page.grid)),
                    size=list(sheet.size),
                    tokens=len(ids),
                    ids=c.digest(np.asarray(ids, dtype="<i4").tobytes()),
                )
                yield meta, sheet, task


def heads(fit, device):
    out = {}
    for arm in ARMS:
        raw = c.check(
            W / "weights" / (arm + ".safetensors"), fit["files"][arm]
        ).read_bytes()
        head = v.Head()
        state = load(raw)
        if any(
            not x.isfinite().all() or x.dtype != torch.float32 for x in state.values()
        ):
            raise ValueError("Invalid projection")
        head.load_state_dict(state, strict=True)
        out[arm] = head.eval().requires_grad_(False).to(device)
    return out


def store(im, weights, file, z, seen):
    q = v.Quote.make(im, weights)
    raw = q.weights.tobytes()
    offset = file.tell()
    file.write(raw)
    image = png(q.page.crop(q.box))
    key = c.digest(image)
    if key not in seen:
        z.writestr(ZipInfo(key + ".png"), image)
        seen.add(key)
    return dict(
        offset=offset, weights=c.digest(raw), box=list(q.box), mass=q.mass, png=key
    )


@torch.inference_mode()
def generate(proc, trunk, probes, panels, d):
    rows = []
    seen = set()
    t0 = m.now()
    with (d / FILES[1]).open("xb") as file, ZipFile(d / FILES[2], "x") as z:
        for name, _ in PANELS:
            for meta, im, task in turns(panels[name], proc):
                t = m.now()
                args, lens, _ = prompt.batch(trunk, [task], device=trunk.device)
                if lens != [len(task.ids)]:
                    raise ValueError("Padding on singleton")
                x = network.encode(trunk, args)
                v0 = m.now()
                data = v.gather(x, [task])
                h, w = meta["grid"]
                out = {
                    a: net(*data).exp()[0, 0].view(h, w).cpu().numpy()
                    for a, net in probes.items()
                }
                del args, x, data
                v1 = m.now()
                preds = {a: store(im, out[a], file, z, seen) for a in ARMS}
                rows.append(
                    dict(
                        panel=name,
                        **meta,
                        arms=preds,
                        shared_s=v0 - t,
                        projections_s=v1 - v0,
                    )
                )
                if len(rows) % 100 == 0:
                    print(
                        "returned",
                        len(rows),
                        len(seen),
                        round(m.now() - t0, 3),
                        flush=True,
                    )
    wall = m.now() - t0
    if len(rows) != 1756:
        raise ValueError("Incomplete panel")
    c.rows(d / FILES[0], rows)
    summary = dict(
        total_s=wall,
        requests=len(rows),
        returns=len(ARMS) * len(rows),
        distinct_images=len(seen),
        tokens=sum(r["tokens"] for r in rows),
    )
    for field in ("shared_s", "projections_s"):
        t = [r[field] for r in rows]
        summary[field] = dict(
            total=sum(t), median=float(np.median(t)), p95=float(np.percentile(t, 95))
        )
    return summary


def run(fit_pin):
    tick = start("read", budget=20)
    if ROOT.exists():
        raise FileExistsError(ROOT)
    fit = receipt("fit", fit_pin)
    panels = roster(fit)
    ledger = {}
    with TemporaryDirectory(dir=W) as tmp:
        d = Path(tmp) / "predictions"
        d.mkdir()
        with m.restore(ledger) as trunk:
            torch.set_float32_matmul_precision("highest")
            proc = project.processor()
            probes = heads(fit, trunk.device)
            meta = generate(proc, trunk, probes, panels, d)
        files = {k: c.sha(d / k) for k in FILES}
        d.rename(ROOT)
    publish(
        "read",
        dict(fit=fit_pin, files=files, engine=ledger, summary=meta),
        tick,
        [
            R / "read.py",
            M / "visual_quote.py",
            M / "prompt.py",
            M / "network.py",
            M / "lookback.py",
            M / "ink.py",
            previous.R / "machine.py",
            previous.R / "project.py",
            "equisymbol/visual_trace.py",
            "radial/stream_folio.py",
            E / "fit.json",
        ],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
