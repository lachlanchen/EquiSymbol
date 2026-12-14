"""Release all answered views and every score plane before interpreting locations."""

from __future__ import annotations

from base64 import b64encode
from dataclasses import asdict
from hashlib import sha256
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import torch
import numpy as np

from radial import stream_scroll as geom
from radial.stream_scroll_reader import Scroll
from radial.stream_visual_quotation import blank_question
from radial.stream_passage_pointer import decisions
from radial.stream_unlabelled_reader import ink_output
from research import reserve_stream_scroll as data
from research import emit_stream_glance as first
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows

train = first.train
SOURCE = "54f7ab8cfe38ffbe8fcdeeb3cdecb324c3d3d50f43a938610d6c29aa624076ee"
PUBLIC = data.PUBLIC
HERE = data.HERE
FREEZE = PUBLIC / "freeze.json"
DEST = HERE / "answers"
FILES = ("rows.gz", "answers.zip", "logits.bin")
CODE = [
    "research/emit_stream_scroll.py",
    "research/emit_stream_glance.py",
    "research/train_stream_glance.py",
    "research/stream_exam_kit.py",
    "research/stream_runtime.py",
] + [
    "radial/stream_" + n + extension
    for n, extension in [
        (x, ".py")
        for x in (
            "scroll",
            "scroll_reader",
            "glance",
            "glance_reader",
            "visual_quotation",
            "visual_encoder",
            "edges",
            "factor_code",
            "image_pointer",
            "passage_pointer",
            "unlabelled_reader",
            "pointer_vision",
            "attention_transfer",
            "thumbnail",
            "folio",
        )
    ]
    + [("thumbnail", ".cpp")]
]
VIEWS = ("paragraph", "article")
CONDITIONS = ("intact", "erased")
ROWS = len(data.LANGS) * data.N * len(VIEWS) * len(CONDITIONS)


def identity(fit):
    info = data.enrolled(SOURCE)
    assert all(
        t["counts"][view]["global_available"] == data.N for t in info["sides"].values() for view in VIEWS
    )
    if sha(train.REG) != first.REG:
        raise ValueError("Training plan changed")
    history = train.document("find", "shift", fit, first.REG, sha(train.ADMISSION))
    assert history["parameters"] == 381666 and history["steps"] == 13575
    return dict(fit=fit, state=history["weights"], source=SOURCE, code={p: sha(p) for p in CODE})


def sources(info):
    for lang in data.LANGS:
        old = None
        large = ""
        for i, q, p, cells in data.reopen(data.PRIVATE / lang, info["sides"][lang]):
            if old is not cells:
                old = cells
                large = data.digest(cells)
            small = p.fingerprint
            digest = q.fingerprint
            for view, page, key in zip(VIEWS, (p.cells, cells), (small, large), strict=True):
                for presentation in CONDITIONS:
                    row = dict(
                        lang=lang,
                        index=i,
                        view=view,
                        condition=presentation,
                        question=digest,
                        page=key,
                        sizes=[len(q), len(page)],
                    )
                    yield row, q, page


def plan(qlen, n):
    for a, b in geom.windows(qlen, n):
        yield "window", a, b - a
    if qlen + n > geom.CAPACITY:
        yield "global", 0, n


class Tape:
    def __init__(self, file, shape):
        self.file = file
        self.layout = iter(plan(*shape))
        self.rows = []

    def __call__(self, view, start, values):
        if next(self.layout) != (view, start, len(values)) or values.dtype != np.float32:
            raise ArithmeticError("Unexpected view")
        geom.check(values, len(values))
        payload = values.astype("<f4", copy=False).tobytes()
        self.rows.append(
            dict(
                view=view,
                start=start,
                n=len(values),
                offset=self.file.tell(),
                bytes=len(payload),
                sha=sha256(payload).hexdigest(),
            )
        )
        self.file.write(payload)

    def finish(self):
        if not self.rows or next(self.layout, None) is not None:
            raise ArithmeticError("Incomplete views")
        return self.rows


def answer(raw, cells, images, used):
    key, errors = geom.Address.receive(raw.packet)
    assert not any(errors) and key.left == raw.left and key.cells(cells) == raw.visual
    pixels = first.serialize(raw.visual)
    name = sha256(pixels).hexdigest()
    if name not in used:
        used.add(name)
        images.writestr(name, pixels)
    return dict(
        left=key.left,
        right=key.right,
        packet=b64encode(raw.packet).decode(),
        score=raw.score,
        picture=raw.visual.fingerprint,
        rgba=name,
        stop="edge",
    )


def old_singleton(net, q, page, erase):
    req = [(q, data.Folio(page))]
    x = net.observe(req)
    p = blank_question(x.page) if erase else x.page
    (a,) = decisions(net.layer(p, x.bank), p)
    y = ink_output(req[0][1], a)
    return dict(left=y.left, right=y.left + len(y.visual), picture=y.visual.fingerprint)


def census(rows):
    assert len(rows) == ROWS
    n = 0
    output = 0
    singletons = 0
    correct = 0
    bands = 0
    places = 0
    for r in rows:
        q, p = r["sizes"]
        assert list(r["arms"]) == list(geom.ARMS)
        if q + p <= geom.CAPACITY:
            singletons += 1
            first = r["arms"]["aligned"]
            correct += int(
                all(v == first for v in r["arms"].values())
                and all(first[k] == v for k, v in r["old"].items())
            )
        else:
            assert r["old"] is None
        assert r["geometry"]["candidates"] == geom.legal(p)
        for s, (v, start, w) in zip(r["logits"], plan(q, p), strict=True):
            assert (s["view"], s["start"], s["n"], s["bytes"], s["offset"]) == (
                v,
                start,
                w,
                w * geom.WIDTH * 4,
                n,
            )
            n += s["bytes"]
            places += geom.legal(w)
            bands += 1
        output += len(geom.ARMS)
    return dict(bytes=n, bands=bands, scores=places, outputs=output, singletons=singletons, same=correct)


@torch.inference_mode()
def collect(model, source, folder):
    start = perf_counter()
    replies = []
    used = set()
    with ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED) as z, (
        folder / "logits.bin"
    ).open("xb") as f:
        for desc, q, cells in sources(source):
            erased = desc["condition"] == "erased"
            tape = Tape(f, desc["sizes"])
            out, diag = model.predict(q, cells, erased=erased, record=tape)
            arms = {a: answer(y, cells, z, used) for a, y in out.items()}
            old = None
            if sum(desc["sizes"]) <= geom.CAPACITY:
                old = old_singleton(model.reader, q, cells, erased)
            replies.append(desc | dict(logits=tape.finish(), geometry=asdict(diag), arms=arms, old=old))
            if len(replies) % 400 == 0:
                print("checked", len(replies), ROWS, round(perf_counter() - start, 2), flush=True)
        stats = census(replies)
        assert stats["bytes"] == f.tell()
    save_rows(folder / "rows.gz", replies)
    return dict(
        readings=ROWS,
        unique=len(used),
        totals=stats,
        collection=perf_counter() - start,
        files={k: sha(folder / k) for k in FILES},
    )


def frozen(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("Expected independent release hash")
    info = read(FREEZE)
    assert identity(info["bindings"]["fit"]) == info["bindings"] and info["readings"] == ROWS
    assert info["files"] == {k: sha(DEST / k) for k in FILES}
    rows = list(load_rows(DEST / "rows.gz", info["files"]["rows.gz"]))
    assert census(rows) == info["totals"]
    return info, rows


def main(fit, source):
    if source != SOURCE or DEST.exists() or FREEZE.exists():
        raise ValueError("Unexpected release")
    start = perf_counter()
    bindings = identity(fit)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    first.previous.fit.data.lens.numerical()
    with train.job(0.64) as owner, TemporaryDirectory(dir=HERE) as temp:
        assert owner.gpus == (0,) and owner.world == 1
        energy = train.energy(owner.gpus)
        model = Scroll.load(fit, device=owner.device)
        root = Path(temp)
        report = collect(model, read(data.RESULT), root)
        assert bindings == identity(fit)
        cost = train.guard(start)
        assert cost["cgroup_peak"] <= 14 * 2**30 and cost["allocated"] < 18 * 2**30
        report.update(cost=cost, energy_mJ=[energy, train.energy(owner.gpus)], bindings=bindings)
        root.rename(DEST)
        write(FREEZE, report)
        print(sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
