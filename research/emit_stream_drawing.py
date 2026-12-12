"""Answer all drawing questions before loading their target geometry."""

import argparse
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
import gzip
import json
import time
import zipfile

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file

from radial.stream_drawing import Memory, Pointer, Question, word_ids
from radial.stream_folio import png
from radial.stream_book_camera import Plate
from radial.stream_unified import Model
from research.train_stream_drawing import FILE, PLAN, MAP, PARAMS, QUIZ, verify, expense
from research.stream_pointer_questions import questions
from research.stream_pointer_sources import D, P, BOOKS, acquire, selected, read, write, sha
from research.stream_caption_pages import inputs

CONFIG = "evidence/stream-v1/preview/camera.json"
PREVIEW = "801ea2a03bb5b0243d4fd244fae727d638da44bace2d44f32a3c23c38462015c"
PAGES = "5e4d1d718cb9da80bbfb5f3f7b082c000eea181c1b92aec22036344115db07a1"
TRAIN = "99ecc41321b11e8a355118f5b10ef6e908f6c4e207cd671c57b40ae698c4a9df"
FONT = (
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-SemiBold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
)
CONDITIONS = ("ink", "lookup", "product", "ordinal", "blind", "shift", "reverse", "photo", "reread")
FOLDS = ("quiz", "test", "new")
LOG = D / "outputs.jsonl.gz"
PIXELS = D / "pixels.zip"
REQUESTS = D / "inputs.json"
FREEZE = P / "freeze.json"


def confirm(pin):
    if not pin or sha(FILE) != pin or sha(CONFIG) != PREVIEW:
        raise ValueError("Unverified fit")
    record = read(FILE)
    assert record["schedule"] == TRAIN and sha(P / "questions.json") == QUIZ
    assert verify(TRAIN)["bindings"] == record["bindings"]
    binds = {
        str(p): sha(p)
        for p in (
            CONFIG,
            FILE,
            Path("research/emit_stream_drawing.py"),
            "research/stream_pointer_questions.py",
            "radial/stream_book_camera.py",
            "radial/stream_unified.py",
            "radial/stream_symbols.py",
            "radial/stream_factor_code.py",
            "radial/stream_routing.py",
            "radial/stream_plate.py",
            "radial/stream_print_label.py",
            "radial/stream_column.py",
            "research/stream_pointer_sources.py",
            "research/stream_caption_pages.py",
            "radial/stream_capture.py",
        )
    }
    for mode in PARAMS:
        assert sha(D / (mode + ".safetensors")) == record["arms"][mode]["state"]
    binds.update({Path(s).name: sha(s) for s in FONT})
    return binds


def rows(part):
    if part not in FOLDS:
        raise ValueError(part)
    return selected(PAGES) if part == "quiz" else [r for r in inputs(part) if r["book"] in BOOKS[:2]]


def cases(part):
    for i, item in enumerate(rows(part)):
        yield item, [(q["question"], q["prompt"], q["language"]) for q in questions(i)]


def picture(text, lang):
    zh = lang == "zh"
    font = ImageFont.truetype(FONT[0 if zh else 1], 34, index=2 if zh else 0)
    x, y, r, b = font.getbbox(text)
    pic = Image.new("L", (r - x + 46, b - y + 25), 248)
    ImageDraw.Draw(pic).text((23 - x, 12 - y), text, font=font, fill=18)
    return pic


def tools(agent):
    data = read(FILE)["arms"]
    a = data["ink"]
    ptr = Pointer.load(agent.books, D / "ink.safetensors", a["dim"], a["state"])
    models = {}
    for mode in ("lookup", "product"):
        c = data[mode]
        net = Question(mode, c["dim"], c["words"])
        net.load_state_dict(load_file(D / (mode + ".safetensors")), strict=True)
        models[mode] = net.eval()
    return ptr, models


class InputCache:
    def __init__(self, agent, ptr, models):
        self.record = {}
        self.data = {}
        self.agent = agent
        self.pointer = ptr
        self.baselines = models
        self.letters = {c: i for i, c in enumerate(read(PLAN)["letters"], 1)}

    def encode(self, q, h, lang):
        if h in self.data:
            return self.data[h]
        start = time.perf_counter()
        wire = self.agent.see(q)
        source = wire.seen.folio.strip_labels()
        y = self.pointer.signals(source)
        read_s = time.perf_counter() - start
        ids = word_ids(wire.seen.view.text, self.letters)
        variants = {m: net(ids[None], torch.tensor([len(ids)]))[0] for m, net in self.baselines.items()}
        stamp = time.perf_counter()
        raw = picture(q, lang)
        photo = self.agent.see(raw).seen
        read_camera = time.perf_counter() - stamp
        proj = photo.view.text
        b = self.agent.see(proj).seen.folio if proj else None
        seq = {
            "ink": y,
            **variants,
            "photo": self.pointer.signals(photo.folio.strip_labels()) if len(photo.folio) else None,
            "reread": self.pointer.signals(b.strip_labels()) if b else None,
        }
        import hashlib

        self.record[h] = dict(
            text=q,
            lang=lang,
            scan=hashlib.sha256(png(raw)).hexdigest(),
            typed=source.fingerprint,
            seen=photo.folio.fingerprint,
            segments=len(photo.folio),
            reading=proj,
            kind=photo.kind,
            exact=proj == q,
            seconds=read_s,
            photo_s=read_camera,
        )
        self.data[h] = seq
        return seq


def variants(mem, average):
    ids = mem.indices
    raw = mem.raw[2:, 2:]
    estimate = (
        average[len(ids) - 1, : len(ids)]
        if len(ids) <= len(average)
        else average[-1, torch.floor((torch.arange(len(ids)) + 0.5) * len(average) / len(ids)).long()]
    )
    return dict(
        ink=mem,
        shift=Memory(mem.source, ids, raw.roll(-1, 0)),
        reverse=Memory(mem.source, ids, raw.flip(0), order=tuple(reversed(ids))),
        blind=Memory(mem.source, ids, torch.zeros_like(raw)),
        ordinal=Memory(mem.source, ids, estimate),
    )


def record_picture(g, bank, persisted):
    if g.digest in persisted:
        return
    cell = png(g.original())
    with Image.open(BytesIO(cell)) as back:
        assert back.convert("RGBA").tobytes() == g.rgba
    persisted.add(g.digest)
    bank.writestr(g.digest + ".png", cell)


def once(agent, query, ptr, controls, seq):
    if controls is None:
        return dict(status="unavailable", indices=[])
    s = seq.get(query, seq["ink"])
    if s is None:
        return dict(status="empty", indices=[])
    value = controls.get(query, controls["ink"])
    t = time.perf_counter()
    pick = value.select(s)
    v, carrier = agent.joint.transfer(pick.visual.strip_labels())
    if len(v.cells):
        assert len(v.objects) == len(v.cells)
    elapsed = time.perf_counter() - t
    rec = pick.receipt()
    rec.update(status="ok", seconds=elapsed, wire=carrier["words"], physical=carrier["objects"])
    return rec


def one_page(agent, work, ptr, item, queries, average, bank, persisted):
    image = acquire(item)
    t = time.perf_counter()
    seen = agent.see(image).seen
    mem = ptr.bind(seen)
    time_read = time.perf_counter() - t
    d = {}
    if mem is not None:
        seen.verify()
        assert isinstance(seen, Plate)
        for g in seen.folio.cells:
            record_picture(g, bank, persisted)
        d.update(
            vote=asdict(seen.vote),
            indices=mem.indices,
            raw=[dict(box=g.box, sha=g.digest) for g in mem.source.cells],
            s=mem.source.fingerprint,
            weights=mem.raw.tolist(),
        )
    out = dict(id=item["id"], png=item["png"], page=d, kind=seen.kind, seconds=time_read, results=[])
    group = variants(mem, average) if mem is not None else None
    for q, k, lang in queries:
        seq = work.encode(q, k, lang)
        arms = {m: once(agent, m, ptr, group, seq) for m in CONDITIONS}
        out["results"].append(dict(prompt=k, outputs=arms))
    return out


@torch.inference_mode()
def collect(pin):
    t, c = time.perf_counter(), time.process_time()
    if any(p.exists() for p in (LOG, PIXELS, REQUESTS, FREEZE)):
        raise FileExistsError("Earlier emission")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    bind = confirm(pin)
    agent, _ = Model.load(CONFIG, expected=PREVIEW, books=True, with_shelf=False)
    ptr, baseline = tools(agent)
    with np.load(MAP, allow_pickle=False) as f:
        average = torch.from_numpy(f["means"])
    work = InputCache(agent, ptr, baseline)
    try:
        for part in FOLDS:
            for _, calls in cases(part):
                for q, h, lang in calls:
                    work.encode(q, h, lang)
        write(REQUESTS, work.record)
        print("queries", len(work.record), time.perf_counter() - t, flush=True)
        sizes = {}
        unique = set()
        with gzip.open(LOG, "xt", encoding="utf8", compresslevel=3) as dest, zipfile.ZipFile(
            PIXELS, "x"
        ) as bank:
            for part in FOLDS:
                n = 0
                for i, (item, calls) in enumerate(cases(part)):
                    out = one_page(agent, work, ptr, item, calls, average, bank, unique)
                    dest.write(
                        json.dumps(dict(part=part, **out), ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    n += len(calls)
                    if (i + 1) % 8 == 0:
                        print(part, i + 1, n, round(time.perf_counter() - t, 2))
                sizes[part] = n
    finally:
        agent.close()
    assert bind == confirm(pin)
    write(
        FREEZE,
        dict(
            bindings=bind,
            fit=pin,
            cost=expense(t, c),
            pictures=len(unique),
            panels=sizes,
            conditions=CONDITIONS,
            files={p.name: sha(p) for p in (REQUESTS, LOG, PIXELS)},
        ),
    )
    print("Sealed", sha(FREEZE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    collect(parser.parse_args().pin)
