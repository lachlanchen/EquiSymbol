"""Collect answers to original and exchanged photographs before reference access."""

from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np
import torch
from equisymbol.document_eye import answer
from . import evidence as e, raw, study as z, pathways as p, learner as u
from .study import c, s


def timebox(fn, *args):
    torch.cuda.synchronize()
    start = perf_counter()
    output = fn(*args)
    torch.cuda.synchronize()
    return output, perf_counter() - start


def retina(camera, shapes, picture, rawq):
    view = camera.page(picture)
    query = camera.ask(rawq, shapes)
    tape = answer.Tape.page(picture, view)
    return dict(
        rgb=tape.rgb,
        frames=tape.area,
        coords=view.boxes,
        mark=view.marks,
        ask=query,
        before=np.array(view.before_limit, dtype=np.int64),
    )


def survey(table, camera, sample, units):
    shapes = p.shapes()
    info = []
    with ZipFile(sample) as src, ZipFile(table, "w") as out:
        assert set(src.namelist()) == {r["sha"] for r in units}
        for index, case in enumerate(units):
            payload = src.read(case["sha"])
            assert c.digest(payload) == case["sha"]
            picture = raw.decode(payload)
            assert list(picture.size) == case["size"]
            values, elapsed = timebox(retina, camera, shapes, picture, case["binary"])
            # Additional isolated-cell measurement. Never used as an input.
            tape = e.restore(values)
            ids, cost = timebox(tape.transcribe, camera)
            values["readback"] = ids
            e.check_shape(case, values)
            data = e.store(out, index, values)
            info.append(
                dict(
                    index=index,
                    photo=case["sha"],
                    question=case["ink"],
                    bank=data,
                    observed=len(tape),
                    found=int(values["before"]),
                    camera_s=elapsed,
                    readback_s=cost,
                )
            )
            if (index + 1) % 16 == 0:
                print("pages", index + 1, flush=True)
    return info


def run(bank, scores, rows, models, prior):
    with ZipFile(bank) as windows, ZipFile(scores, "w") as output:

        def get(i):
            chunk, digest = e.load(windows, i)
            assert digest == rows[i]["bank"]
            return chunk

        page = get(0)
        for index, row in enumerate(rows):
            nxt = get((index + 1) % len(rows))
            choices = {}
            arrays = {}
            timing = {}
            pair = {index: page, (index + 1) % len(rows): nxt}
            for mode, (j, k) in p.order(index, len(rows)).items():
                marks = pair[j]["mark"]
                ask = pair[k]["ask"]
                tape = e.restore(pair[j])
                tasks = list(p.METHODS)
                if mode == "normal":
                    tasks.append(p.WARM)
                for key in tasks:
                    stamp = perf_counter()
                    post = (
                        answer.quotation(prior, marks, ask)
                        if key == p.WARM
                        else answer.readout(models[key], marks, ask)
                    )
                    assert np.isfinite(post).all()
                    choices.update(e.emit(tape, post, key, mode))
                    tag = e.key_of(key, mode)
                    arrays[tag] = post
                    timing[tag] = perf_counter() - stamp
            assert len(choices) == 13
            row.update(
                scores=e.store(output, index, arrays), emitted=choices, timing=timing
            )
            if (index + 1) % 16 == 0:
                print("replies", index + 1, flush=True)
            page = nxt


@torch.inference_mode()
def main(*pins):
    t, bound = p.start("write", z.R / "write.py", *e.files(), gpu=True)
    records = e.compare(pins)
    stream = z.read("streams", records["field"]["streams"])
    src = z.read("reservation", stream["reservation"])
    units = e.units(src)
    start = s.energy()
    torch.set_float32_matmul_precision("highest")
    camera, _ = p.scanner(stream["calibration"])
    models = {k: u.restored(rec) for k, rec in records.items()}
    prior = u.inherited().cuda().requires_grad_(False).eval()
    work = z.W
    rows = []

    def export(f):
        rows.extend(survey(f, camera, z.file(src, "sample.zip"), units))

    files = {e.BANK: c.install(work / e.BANK, export)}
    files[e.SCORES] = c.install(
        work / e.SCORES, lambda f: run(work / e.BANK, f, rows, models, prior)
    )
    files[e.RECORD] = c.rows(work / e.RECORD, rows)
    summary = {
        name: sum(r[name] for r in rows)
        for name in ("observed", "found", "camera_s", "readback_s")
    }
    z.publish(
        "write",
        t,
        bound,
        files=files,
        models=list(pins),
        calibration=stream["calibration"],
        reservation=stream["reservation"],
        photos=len(rows),
        streams=records["field"]["streams"],
        measure=s.measure(start),
        sensor=summary,
        answers=len(rows) * 13,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
