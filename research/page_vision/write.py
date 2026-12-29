"""Read the complete evaluation population without opening its answers."""

from dataclasses import dataclass
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np
import torch
from safetensors.torch import load_file
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from equisymbol.document_eye import pages, runtime, neighbors, reread, full_vision as v
from research.document_eye import evidence
from research.reading_neighbors.learning import STATE
from . import study as h, training as t, batches as a
from .study import c, z, prior, previous, ENERGY

CAMERAS = ("mark", "near", *h.ARMS)
ACTIONS = (*CAMERAS, "exchange_q", "exchange_p")
MODES = {
    "isolated": ("mark", None),
    "page": ("mark", "mark"),
    **{k: ("mark", k) for k in CAMERAS[1:]},
    **{"move_" + k: (k, k) for k in CAMERAS[1:]},
    "other_q": ("exchange_q", "predict"),
    "other_p": ("exchange_p", "predict"),
}


def contract():
    return [
        *h.model_code(),
        h.R / "write.py",
        h.R / "training.py",
        h.path("preflight"),
        z.R / "evidence.py",
        prior.R / "learning.py",
        prior.path("fit"),
        h.S / "reread.py",
        h.S / "neighbors.py",
        *[h.path(arm) for arm in h.ARMS],
    ]


def photos(key):
    return key + ".zip"


def ledger(key):
    return key + ".jsonl.gz"


@dataclass
class Page:
    id: int
    page: pages.Page
    question: pages.Page
    arrays: dict
    seconds: dict


def letters(labels, marks, sites):
    ids = neighbors.winners(marks)
    return "".join(labels[int(k)] for k in ids[sites])


def attach(data, previous_fit, fits):
    base = a.reader(data)
    eye = reread.Reader.attach(
        base,
        prior.file(previous_fit, STATE),
        sha256=previous_fit["files"][STATE],
        base_sha256=base.stamp,
        policy="reread",
    )
    assert eye.about["parameters"] == previous_fit["total_parameters"]
    exps = {}
    for kind, d in fits.items():
        assert d["verified"] and d["stage"] == kind
        net = v.Reader(kind, base.camera.fovea.bank).to(base.camera.device)
        net.load_state_dict(load_file(h.file(d, kind + ".safetensors")), strict=True)
        assert t.fingerprint(net) == d["pass_time"][-1]["sha"]
        exps[kind] = (net.eval().requires_grad_(False), d["temperature"]["chosen"])
    return eye, exps


def prepare(eye, exps, album, units, i):
    u = units[i]
    raw = previous.pixel(album, u)
    start = t.now()
    page = eye.page(raw)
    query = eye.question(pages.printed(u["binary"]))
    assert page.origin == "photograph" and list(page.picture.size) == u["size"]
    view = page.view
    times = {"camera": t.now() - start}
    record = dict(
        coords=view.boxes, frames=page.boxes, mark=view.marks, ask=query.view.marks
    )
    start = t.now()
    read = neighbors.read(eye.correction, eye.model.prior.directions, view.marks)
    record.update(near=read.corrected, scores=read.scores)
    middle = t.now()
    times["near"] = middle - start
    f = eye.camera.fovea
    geometry = torch.as_tensor(view.marks[:, 10:], device=eye.camera.device)
    x = v.assemble(*v.acquire(f, page.picture, view.boxes), geometry)
    times["second_look"] = t.now() - middle
    for k, (net, tau) in exps.items():
        start = t.now()
        record[k] = v.read(net, x, tau)
        times[k] = t.now() - start
    for k in CAMERAS:
        assert np.array_equal(record[k][:, 10:], view.marks[:, 10:])
    return Page(i, page, query, record, times)


def emit(eye, album, i, key, photo, question, arrays, times):
    cam = key if key in CAMERAS else "predict"
    start = t.now()
    reply, obs = reread.estimate(eye, photo.page, question.question, photo.arrays[cam])
    times["selection_" + key] = t.now() - start
    arrays[key + "_field"] = reply.posterior
    arrays[key + "_isolated"] = obs
    sites = list(reply.sites)
    files = {}
    rects = []
    if sites:
        glyphs = reply.glyphs
        tape = Carrier.make(lexicon(), glyphs).payload
        show, rects = print_run.proof(glyphs)
        visual = png(show)
        runtime.verify(tape, visual, rects, glyphs)
        for suffix, stream in (("eqg", tape), ("png", visual)):
            path = f"{i}/{key}.{suffix}"
            files[path] = c.digest(stream)
            album.writestr(ZipInfo(path), stream)
    times["archive_" + key] = t.now() - start - times["selection_" + key]
    return dict(
        page=photo.id,
        query=question.id,
        sites=sites,
        stop=reply.stop,
        frames=reply.boxes,
        identity=reply.ink,
        isolated=reply.text,
        body=files,
        locations=[list(r) for r in rects],
    )


def collect(eye, exps, units, inp, out, rows):
    with ZipFile(inp) as src:
        first = current = prepare(eye, exps, src, units, 0)
        for i, unit in enumerate(units):
            donor = (
                prepare(eye, exps, src, units, i + 1) if i + 1 < len(units) else first
            )
            assert i == unit["index"] == current.id and current.id != donor.id
            arrays = dict(current.arrays)
            times = dict(current.seconds)
            deliveries = {}
            for k in ACTIONS:
                deliveries[k] = emit(
                    eye,
                    out,
                    i,
                    k,
                    donor if k == "exchange_p" else current,
                    donor if k == "exchange_q" else current,
                    arrays,
                    times,
                )
            readings = {}
            for name, (act, arm) in MODES.items():
                d = deliveries[act]
                frame = donor if act == "exchange_p" else current
                readings[name] = (
                    letters(eye.labels, frame.arrays[arm], d["sites"])
                    if arm
                    else d["isolated"]
                )
            pin = evidence.store(out, i, arrays)
            rows.append(
                dict(
                    index=i,
                    source=unit["sha"],
                    question=unit["ink"],
                    delivered=deliveries,
                    readings=readings,
                    seconds=times,
                    arrays=pin,
                    pre_limit=current.page.view.before_limit,
                )
            )
            current = donor
            if i % 32 == 31:
                print(i + 1, len(units), flush=True)


def timings(rows):
    def interval(values):
        a = np.array(values)
        return dict(
            mean=float(a.mean()),
            median=float(np.median(a)),
            p95=float(np.percentile(a, 95)),
            total=float(a.sum()),
        )

    elapsed = [r["seconds"] for r in rows]
    result = {k: interval([t[k] for t in elapsed]) for k in elapsed[0]}
    for act in CAMERAS:
        for sel in set(("mark", act)):
            names = ["camera", "selection_" + sel]
            if act in h.ARMS:
                names += ["second_look", act]
            elif act == "near":
                names += ["near"]
            result[act + "_at_" + sel] = interval(
                [sum(t[n] for n in names) for t in elapsed]
            )
    return result


@torch.inference_mode()
def main(near, *pins):
    start, bind = h.start("write", *contract(), gpu=True)
    pairs = dict(zip(h.ARMS, pins, strict=True))
    fits = {k: h.record(k, p) for k, p in pairs.items()}
    control = fits["local"]
    assert all(
        (d["plan"], d["mask"], d["steps"], d["collect"], d["preflight"])
        == tuple(control[x] for x in ("plan", "mask", "steps", "collect", "preflight"))
        for d in fits.values()
    )
    stamp = h.record("collect", control["collect"])["reservation"]
    reservation, groups = h.units(stamp)
    other = prior.read("fit", near)
    assert other["reservation"] == reservation["neighbors"]
    torch.set_float32_matmul_precision("highest")
    energy = ENERGY.energy()
    before = t.now()
    eye, exps = attach(reservation, other, fits)
    ready = t.now()
    files = {}
    run = {}
    for split, (units, archive) in groups.items():
        rows = []
        boot = t.now()

        def write(file):
            with ZipFile(file, "w") as a:
                collect(eye, exps, units, archive, a, rows)

        print(split, len(units), flush=True)
        files[photos(split)] = c.install(h.W / photos(split), write)
        files[ledger(split)] = c.rows(h.W / ledger(split), rows)
        assert len(rows) == len(units)
        run[split] = dict(n=len(units), seconds=timings(rows), elapsed=t.now() - boot)
    after = t.now()
    gpu = ENERGY.measure(energy)
    assert gpu["allocated"] < 23 << 30
    h.finish(
        "write",
        start,
        bind,
        fits=pairs,
        older=near,
        reservation=stamp,
        files=files,
        modes=MODES,
        cameras=CAMERAS,
        actions=ACTIONS,
        panels=run,
        load_s=ready - before,
        elapsed_s=after - ready,
        board=gpu,
        about=eye.about,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
