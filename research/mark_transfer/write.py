"""Generate seven single-pass replies to each held request. No key text."""

from base64 import b64encode
from zipfile import ZipFile, ZipInfo
import sys
import json
import time
import numpy as np
import torch
from safetensors.torch import load_file

from equisymbol import reading_recipes
from equisymbol.document_eye import (
    pages,
    companion,
    session,
    runtime,
    mark_transfer as m,
)
from . import study as h, learn as u, fit
from .study import c, z, s

LOG = "generation.gz"
VIEWS = ("same", "other_q", "other_p")
CORE = ("written.eqg", "written.png", "decisions.eqg")


def rotate(i):
    k = i % len(h.ARMS)
    return h.ARMS[k:] + h.ARMS[:k]


def scenario(arm):
    if arm not in h.ARMS:
        raise KeyError(arm)
    view = arm if arm in VIEWS else "same"
    kind = arm if arm in ("ink", "image") else "field"
    version = arm if arm in ("off", "moved") else "on"
    return view, kind, version


def current(pin):
    r = h.read("fit", pin)
    before = h.read("preflight", r["preflight"])
    layout = h.read("views", before["views"])
    school = h.read("lessons", layout["lessons"])
    assert (
        before["views"] == r["views"]
        and before["order"] == r["order"] == school["order"]
    )
    assert r["steps"] == before["steps"]
    h.file(r, fit.LOG)
    return r, school["reservation"]


def restore(writer, r):
    result = {"ink": None}
    assert writer.about == r["system"]
    for key in u.ARMS:
        release = load_file(h.file(r, fit.save_path(key)))
        obj = m.Change(writer.net.model, key)
        obj.load_state_dict(release, strict=True)
        assert u.learn.digest(obj.state_dict()) == r["models"][key]["digest"]
        assert all(t.isfinite().all() for t in obj.parameters())
        result[key] = obj.eval().requires_grad_(False).to(writer.net.device)
    return result


def pack(array, dtype):
    return b64encode(np.asarray(array, dtype).tobytes()).decode("ascii")


def guide(eye, source, question, bank):
    t = u.now()
    page = eye.page(h.previous.pixel(bank, source))
    p = u.now()
    reply = eye.ask(pages.printed(question["binary"]), page=page)
    r = u.now()
    item = m.from_reply(reply)
    end = u.now()
    assert list(page.picture.size) == source["size"]
    boxes = page.boxes
    assert (np.asarray(boxes, "<i4") == boxes).all()
    record = dict(
        photo=source["index"],
        original=page.key,
        asked=question["index"],
        question=reply.question.key,
        sites=len(boxes),
        box=pack(boxes, "<i4"),
        probability=pack(reply.posterior[:, 0], "<f8"),
        selected=list(map(int, reply.sites)),
        plan=item.plan.record(),
        view=pages.identity(item.picture),
        field=item.field.describe(),
        signal=pack(item.field.signal(), "<f4"),
        seconds=dict(photo=p - t, read=r - p, view=end - r, front=end - t),
    )
    return item, record


def append(handle, i, writer, models, eye, bank, current, other, stamp):
    start = u.now()
    shots = {}
    traces = {}
    replies = {}
    with ZipFile(handle, "w") as out:
        for arm in rotate(i):
            view, kind, version = scenario(arm)
            if view not in shots:
                shots[view], traces[view] = guide(
                    eye,
                    other if view == "other_p" else current,
                    other if view == "other_q" else current,
                    bank,
                )
            before = u.now()
            written = m.write(writer, shots[view], models[kind], version=version)
            raw, assets = written.export()
            stop = u.now()
            assert (
                raw["view"] == traces[view]["view"]
                and raw["question"] == traces[view]["question"]
            )
            raw["files"] = {k: raw["files"][k] for k in CORE}
            for key in CORE:
                assert c.digest(assets[key]) == raw["files"][key]
                out.writestr(ZipInfo(f"{arm}/{key}"), assets[key])
            raw["through_output_s"] = stop - before
            replies[arm] = raw
        assert len(shots) == 3
        record = dict(
            index=i,
            source=current["sha"],
            stamp=stamp,
            views=traces,
            arms=replies,
            order=list(rotate(i)),
            seconds=u.now() - start,
        )
        out.writestr(
            ZipInfo("request.json"),
            c.orjson.dumps(record, option=c.orjson.OPT_SORT_KEYS),
        )


def name(i):
    return f"responses/{i:03d}.zip"


def record(path, digest, stamp):
    with ZipFile(c.check(path, digest)) as zf:
        row = c.orjson.loads(zf.read("request.json"))
    if row["stamp"] != stamp:
        raise ValueError("Changed generation")
    return row


def run(writer, eye, bank, checkpoint, units, stamp, start, resume):
    models = restore(writer, checkpoint)
    files = {}
    ledger = []
    existing = sum((h.W / name(i)).exists() for i in range(len(units)))
    if existing != int(resume):
        raise ValueError("Partial generation needs explicit verification")
    for i, item in enumerate(units):
        key = name(i)
        path = h.W / key
        if i < existing:
            assert not path.is_symlink()
            files[key] = c.sha(path)
        else:
            files[key] = c.install(
                path,
                lambda f: append(
                    f,
                    i,
                    writer,
                    models,
                    eye,
                    bank,
                    item,
                    units[(i + 1) % len(units)],
                    stamp,
                ),
            )
        r = record(path, files[key], stamp)
        assert (
            r["index"] == i
            and r["source"] == item["sha"]
            and r["order"] == list(rotate(i))
        )
        ledger.append(dict(index=i, digest=files[key], seconds=r["seconds"]))
        if i == 0 or (i + 1) % 8 == 0:
            print(
                i + 1,
                len(units),
                "completed",
                round(time.perf_counter() - start[0], 2),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
        if (
            sum(v["seconds"] for v in ledger[:existing])
            + time.perf_counter()
            - start[0]
            > 14395
        ):
            raise TimeoutError("Combined write budget")
    files[LOG] = c.rows(h.W / LOG, ledger)
    return files, ledger


def main(pin, resume="0"):
    t, b = h.start(
        "write",
        h.R / "write.py",
        h.R / "fit.py",
        h.path("fit"),
        h.path("preflight"),
        *u.dependencies(),
        gpu=True,
    )
    checkpoint, reservation = current(pin)
    data, units = h.sources(reservation)
    package = z.read("package", data["package"])
    assert not torch.cuda.is_initialized()
    stamp = c.digest(json.dumps(b, sort_keys=True))
    energy = s.energy()
    with (
        session.open_reader(writer=True, pin=package["files"][runtime.NAME]) as app,
        reading_recipes.writer(app.writer._writers.app, "ink") as writer,
        ZipFile(h.file(data, h.PHOTOS)) as photos,
    ):
        opened = u.now() - t[0]
        files, ledger = run(
            writer, app.eye, photos, checkpoint, units, stamp, t, resume
        )
        measured = s.measure(energy)
        instruments = dict(eye=app.eye.about, writer=writer.about)
    h.publish(
        "write",
        t,
        b,
        fit=pin,
        reservation=reservation,
        files=files,
        stamp=stamp,
        inputs=len(units),
        calls=len(units) * len(h.ARMS),
        modes=list(h.ARMS),
        limit=m.LIMIT,
        request=companion.REQUEST,
        models=instruments,
        restored=int(resume),
        opened_s=opened,
        seconds=sum(x["seconds"] for x in ledger),
        measured=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
