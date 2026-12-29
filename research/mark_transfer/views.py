"""Run the unmodified optical model once on each admitted training page."""

from base64 import b64decode, b64encode
from collections import defaultdict
from io import BytesIO
from zipfile import ZipFile, ZipInfo
from time import perf_counter
import sys
import os

import numpy as np
from PIL import Image
import torch

from equisymbol.document_eye import runtime, pages, mark_transfer as m
from equisymbol.visual_dialogue import print_run, reading_field
from research.document_eye import raw

from . import study as h, turns
from .study import c, z, s

VIEWS = "train.zip"
LOG = "observations.gz"


def ink(case):
    data = b64decode(case["pixels"], validate=True)
    assert c.digest(data) == case["question"]
    return pages.printed(data)


def question(case):
    canvas, _ = print_run.proof(ink(case), width=1024, margin=0, leading=4)
    return pages.matte(canvas)


def entry(k):
    return f"{k}.png"


def signals(v):
    line = np.frombuffer(b64decode(v["signal"], validate=True), "<f4")
    assert (
        len(line) == np.prod(v["field"]["shape"])
        and m.identity(line) == v["field"]["signal"]
    )
    return line


def render(net, page, record, album):
    q = ink(record)
    reply = net.ask(q, page=page)
    item = m.from_reply(reply)
    assert pages.identity(question(record)) == reply.question.key
    field = item.field
    signal = field.signal()
    error = abs(signal @ (1 + field.counts.reshape(-1)))
    lhs = np.square(signal.astype(np.float64)) @ (1 + field.counts.reshape(-1))
    rhs = field.mean * (1 - field.mean) * field.counts.sum()
    assert error < 1e-3 and lhs <= rhs + 1e-4
    buf = BytesIO()
    item.picture.save(buf, "PNG", compress_level=1)
    binary = buf.getvalue()
    album.writestr(ZipInfo(entry(record["index"])), binary)
    hq, wq = reading_field.grid(item.question.size, 384)
    return dict(
        index=record["index"],
        row=record["row"],
        question=reply.question.key,
        original=page.key,
        source=record["image"],
        view=pages.identity(item.picture),
        pixels=c.digest(binary),
        grid_question=[hq, wq],
        decision_count=len(record["y"]),
        n_visual_positions=len(signal) + hq * wq,
        signal=b64encode(signal.tobytes()).decode("ascii"),
        field=field.describe(),
        bands=item.plan.record(),
        selected=len(reply.sites),
        seen=len(reply.posterior),
        nonconstant=bool(signal.any()),
        center_error=float(error),
        energy=float(lhs),
        upper=float(rhs),
    )


def produce(handle, model, archive, items, done):
    by_file = defaultdict(list)
    for r in items:
        by_file[r["file"]].append(r)
    all_files = len(by_file)
    t = perf_counter()
    with ZipFile(handle, "w") as bank:
        for _, name, binary in raw.blocks(archive, ("train",)):
            cases = by_file.pop(name, None)
            if not cases:
                continue
            page = model.page(raw.decode(binary))
            for item in cases:
                assert (
                    item["image"] == c.digest(binary)
                    and list(page.picture.size) == item["size"]
                )
                result = render(model, page, item, bank)
                done.append(result)
                if len(done) % 256 == 0:
                    print(
                        len(done),
                        "training views",
                        all_files - len(by_file),
                        "photos",
                        round(perf_counter() - t, 1),
                        "s",
                        flush=True,
                    )
            del page
    assert not by_file


def open_view(album, view):
    raw_bytes = album.read(entry(view["index"]))
    assert c.digest(raw_bytes) == view["pixels"]
    with Image.open(BytesIO(raw_bytes)) as source:
        image = source.convert("RGB")
    assert pages.identity(image) == view["view"]
    return image


def main(pin):
    t, b = h.start(
        "views",
        h.R / "views.py",
        h.R / "turns.py",
        h.path("reservation"),
        h.path("lessons"),
        gpu=True,
    )
    doc = h.read("lessons", pin)
    assert doc["qualified"]
    ids = h.read("reservation", doc["reservation"])
    pack = z.read("package", ids["package"])
    items = list(h.rows(doc, turns.TURNS))
    archive = z.source(ids["archive"])
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    energy = s.energy()
    model = runtime.Reader.load(pin=pack["files"][runtime.NAME], device="cuda")
    layout = []
    files = {
        VIEWS: c.install(
            h.W / VIEWS, lambda f: produce(f, model, archive, items, layout)
        )
    }
    measured = s.measure(energy)
    layout.sort(key=lambda v: v["index"])
    assert [v["row"] for v in layout] == [r["row"] for r in items]
    files[LOG] = c.rows(h.W / LOG, layout)
    assert list(c.consume(h.W / LOG, files[LOG])) == layout
    with ZipFile(c.check(h.W / VIEWS, files[VIEWS])) as album:
        assert len(album.namelist()) == len(layout)
        for j, v in enumerate(layout):
            assert j == v["index"]
            if j % 128 == 0:
                open_view(album, v)
            else:
                assert c.digest(album.read(entry(j))) == v["pixels"]
            signals(v)
    h.publish(
        "views",
        t,
        b,
        files=files,
        lessons=pin,
        measured=measured,
        system=model.about,
        views=len(items),
        marks=sum(v["seen"] for v in layout),
        nonconstant=sum(v["nonconstant"] for v in layout),
        empty=sum(not v["seen"] for v in layout),
        maximum_center_error=max(v["center_error"] for v in layout),
        total_energy=sum(v["energy"] for v in layout),
        total_bound=sum(v["upper"] for v in layout),
        image_positions=sum(v["n_visual_positions"] for v in layout),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
