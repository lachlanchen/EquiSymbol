"""One sealed crossing of the native writer and the local image reader."""

from io import BytesIO
import sys
import time
from zipfile import ZipFile, ZipInfo, ZIP_STORED

from PIL import Image
import torch
from equisymbol.ink_translation.runtime import Engine
from research.ink_translation import read
from . import study as s, session
from .study import trained, c

PACKETS = "packets.zip"
RECORDS = "translations.jsonl.gz"
SOURCE = tuple(
    trained.E / (k + ".py") for k in ("addresses", "model", "pen", "runtime", "reading")
)


def material(d):
    release = trained.read("outputs", d["outputs"])
    assert release[d["arm"]] == d["trained"]
    originals = trained.read("inputs", release["inputs"])
    pics = trained.read("photos", originals["photos"])
    spec = trained.read("reservation", originals["reservation"])
    assert (
        pics["reservation"] == originals["reservation"]
        and originals["book"] == d["book"]
    )
    return originals, read.offered(pics, spec)


def sources(d):
    cases, groups = material(d)
    sequence = iter(trained.rows(cases, read.PACKETS))
    with ZipFile(trained.file(cases, read.STRIPS)) as strips:
        for panel, owner, key, rows in groups:
            with ZipFile(trained.file(owner, key)) as archive:
                for q in trained.rows(owner, rows):
                    h = next(sequence)
                    assert read.source(q, panel) == {
                        k: h[k] for k in ("panel", "photo", "order", "group", "domain")
                    }
                    raw = archive.read(q["photo"] + ".png")
                    assert c.digest(raw) == q["photo"]
                    uid = h["picture"]["packet"]
                    packet = None
                    if uid:
                        packet = strips.read(uid + ".eqr")
                        assert c.digest(packet) == uid
                    yield h, raw, packet
        assert next(sequence, None) is None


def native(engine, packet, sink):
    if packet is None:
        return dict(status="unread")
    start = time.perf_counter()
    row = engine.reader.inspect(packet)
    if row.status != "ready" or not any(v not in (32, 127) for v in row.marks):
        return dict(status="unwritable", source=sink(packet))
    ready = time.perf_counter()
    a = engine.respond(packet, multiple=False)
    done = time.perf_counter()
    steps = engine.ink.reopen(a.packet) if a.packet else []
    return dict(
        status="ready",
        source=sink(packet),
        text=a.text,
        trace=a.trace,
        actions=steps,
        stop=a.trace["parts"][0]["stop"],
        output=sink(a.packet),
        check_s=ready - start,
        write_ms=1000 * (done - ready),
        elapsed=1000 * (done - start),
    )


def browser(v, sink):
    out = v.copy()
    for k in ("source", "output"):
        if k in v:
            out[k] = sink(v[k])
    if v["status"] == "ready":
        assert len(v["parts"]) == 1
        out["actions"] = out.pop("history")
        out["stop"] = out["parts"][0]["stop"]
    return out


def run(doc, path):
    rows = []
    start = time.perf_counter()
    index = trained.W / "testing.json"
    assert c.read(index) == doc["spec"]
    engine = Engine.load(root=trained.W, index=index)
    assert engine.sha == doc["weights"]
    init = time.perf_counter() - start
    seen = set()
    with ZipFile(path, "w", compression=ZIP_STORED) as archive, session.Session(
        doc
    ) as writer:

        def keep(blob):
            if not blob:
                return None
            h = c.digest(blob)
            if h not in seen:
                archive.writestr(ZipInfo(h + ".eqr"), blob)
                seen.add(h)
            return h

        for j, (q, source, e) in enumerate(sources(doc)):
            # Feed the actual old EQR without re-reading its page in one condition.
            old = browser(writer.ask(e), keep) if e else dict(status="unread")
            with Image.open(BytesIO(source)) as image:
                begin = time.perf_counter()
                new = writer.ask(image)
                elapsed = time.perf_counter() - begin
            record = read.source(q, q["panel"])
            record.update(
                initial=keep(e),
                same=old,
                fresh=browser(new, keep),
                dense=native(engine, new.get("source"), keep),
                elapsed_s=elapsed,
            )
            rows.append(record)
            if j % 25 == 0:
                print(
                    "page",
                    j,
                    q["panel"],
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    return rows, dict(
        native_s=init,
        browser=writer.init,
        packets=len(seen),
        seconds=time.perf_counter() - start,
    )


def main(pin):
    torch.set_num_threads(1)
    t, b = s.begin(
        "outputs",
        c.check(s.path("calibration"), pin),
        s.R / "session.py",
        s.R / "emit.py",
        session.CLIENT,
        *SOURCE,
        trained.R / "read.py",
    )
    proof = s.read("calibration", pin)
    export = s.read("export", proof["export"])
    result = []

    def make(f):
        result.extend(run(export, f))

    key = c.install(s.W / PACKETS, make)
    rows, cost = result
    s.finish(
        "outputs",
        t,
        b,
        files={PACKETS: key, RECORDS: c.rows(s.W / RECORDS, rows)},
        init=cost,
        segments=len(rows),
        calibration=pin,
        export=proof["export"],
        prior=export["outputs"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
