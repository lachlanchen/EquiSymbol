"""Run the app without a writer or lookup. Store unmodified native files."""

from __future__ import annotations

from base64 import b64decode
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import gc
import sys
import torch

from equisymbol import bilingual_reader as br, turn_reader as reader
from equisymbol.day import workbook, bilingual
from research.direct_reader import worker
from . import study as s, panel, manifest
from .study import c


def dependencies():
    return [
        s.R / "emit.py",
        s.R / "panel.py",
        "research/direct_reader/worker.py",
        s.E / "day/bilingual.py",
        s.E / "day/workbook.py",
        s.E / "direct_reader.py",
        s.E / "turn_reader.py",
        s.E / "window_reader.py",
        s.E / "window_system.py",
        s.E / "reading_session.py",
        s.E / "page_reflow.py",
        s.E / "alphabet_attention.py",
        s.E / "page_packets.py",
        s.E / "visual_features.py",
        s.E / "immediate.py",
        s.E / "phrase_system.py",
        s.E / "day/desk.py",
        "radial/stream_folio.py",
        *[s.E / "day/static" / p for p in ("lens.js", "lens.html", "lens.css")],
    ]


def load_original():
    inherited = reader.Reader.restore(
        arm="joint",
        state=None,
        joint=manifest.JOINT,
        camera=s.old.read("region", manifest.CAMERA)["final"],
        root=reader.DEFAULT,
        device="cpu",
        graphs=False,
        bank=[],
    )
    return inherited


def trial(net):
    # Equivalent to Desk.load after the named adapter has been installed.
    # The action and release stay fixed during the entire comparison.
    entry = bilingual.metadata()
    workbook.READERS["bilingual"] = entry
    desk = workbook.Desk()
    desk.key = "bilingual"
    desk.engine = net
    return desk


def request(page, question):
    def raw(data):
        if isinstance(data, str):
            return dict(kind="text", data=data)
        return dict(kind="pixels", data=workbook.encode(data))

    return dict(
        mode="lens",
        reader="bilingual",
        page=raw(page),
        question=raw(question),
        previous=None,
    )


def run(desk, r, mode, paper, prompt, save):
    record = dict(
        i=r["i"],
        id=r["id"],
        group=r["group"],
        language=r["language"],
        mode=mode,
        image=c.digest(paper),
        ask=None if prompt is None else c.digest(prompt),
    )
    if prompt is None:
        return dict(**record, failure="question_print")
    try:
        result = desk.answer(request(paper, prompt))
    except (ValueError, OSError) as err:
        return dict(**record, failure=type(err).__name__)
    assert (
        result["native"] and result["release"] == br.PIN and not result["used_previous"]
    )
    assert result["action"] in ("declined", "quote")
    keys = result["strips"]
    assert ("answer" in keys) == (result["action"] == "quote")
    assert ("capture" in keys) == (mode != "typed")
    blobs = result.pop("blobs")
    for pin, payload in blobs.items():
        raw = b64decode(payload, validate=True)
        assert c.digest(raw) == pin
        save(pin, raw)
    timing = {key: result.pop(key) for key in ("warm_s", "seconds", "restore_s")}
    return dict(**record, failure=None, native=result, timing=timing)


def compare(net, d):
    table = []
    desk = trial(net)
    for args in panel.inputs(d, sample=True):
        outcome = run(desk, *args, lambda *_: None)
        outcome.pop("timing", None)
        table.append(outcome)
    assert len(table) == 8
    return table


def prepare(pin):
    t, b = s.start("construct", *dependencies(), s.path("panel"))
    d = s.read("panel", pin)
    assert manifest.build() == c.read(s.path("reader"), br.PIN)
    torch.set_num_threads(1)
    start = perf_counter()
    old = load_original()
    restore = perf_counter() - start
    before = worker.state(old)
    del old
    gc.collect()
    begin = perf_counter()
    direct, cuts = br.assemble()
    elapsed = perf_counter() - begin
    after = worker.state(direct)
    assert before == after
    normal = compare(br.Reader(direct, cuts, summarize=False), d)
    fast = compare(br.Reader(direct, cuts, summarize=True), d)
    equal = [x == y for x, y in zip(normal, fast, strict=True)]
    valid = [x["failure"] is None for x in normal]
    faster = all(equal) and all(valid)
    assert not torch.cuda.is_initialized()
    new = c.read(s.path("reader"), br.PIN)
    s.finish(
        "construct",
        t,
        b,
        panel=pin,
        verified=True,
        parameters=before["parameters"],
        trained=new["trainable"],
        restore_s=elapsed,
        original_s=restore,
        bytes=new["bytes"],
        identity=worker.represent(before),
        same=sum(equal),
        usable=sum(valid),
        n=len(equal),
        summarize=faster,
        original=worker.represent(normal),
        compact=worker.represent(fast),
    )


def emit(pin):
    t, b = s.start("freeze", *dependencies(), s.path("construct"))
    d = s.read("construct", pin)
    assert d["verified"]
    doc = s.read("panel", d["panel"])
    torch.set_num_threads(1)
    start = perf_counter()
    net = br.Reader.load(summarize=d["summarize"])
    desk = trial(net)
    loaded = perf_counter() - start
    rows = []
    used = set()

    def build(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=3) as out:

            def save(pin, raw):
                if pin not in used:
                    out.writestr(pin, raw)
                    used.add(pin)

            for args in panel.inputs(doc):
                rows.append(run(desk, *args, save))
                if len(rows) % 96 == 0:
                    print(
                        "served",
                        len(rows),
                        round(perf_counter() - start, 2),
                        flush=True,
                    )

    files = {
        s.PIXELS: c.install(s.W / s.PIXELS, build),
        s.APPS: c.rows(s.W / s.APPS, rows),
    }
    assert len(rows) == 1512 and doc["n"] == 504
    assert list(c.consume(s.W / s.APPS, files[s.APPS])) == rows
    with ZipFile(s.W / s.PIXELS) as bank:
        assert len(bank.namelist()) == len(used) and all(
            c.digest(bank.read(h)) == h for h in used
        )
    number = len(rows)
    assert not torch.cuda.is_initialized()
    s.finish(
        "freeze",
        t,
        b,
        verified=True,
        panel=d["panel"],
        construct=pin,
        readings=number,
        images=len(used),
        bad=sum(x["failure"] is not None for x in rows),
        restore_s=loaded,
        files=files,
    )


if __name__ == "__main__":
    {"construct": prepare, "emit": emit}[sys.argv[1]](sys.argv[2])
