"""Pass anonymous pictures through the local API, then close the four ledgers."""

from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo
from PIL import Image
from equisymbol.reading_order.bridge import Bridge, fail
from equisymbol.coherent_reading.reader import Reader
from research.following_ink import study as fi
from . import reserve as r, study as s
from .study import c

OUTPUT = "order.jsonl.gz"
INK = "glyphs.zip"
INDEX = "candidate.json"
BIND = [
    s.R / "emit.py",
    s.E / "__init__.py",
    s.E / "bridge.py",
    "equisymbol/paired_stream.py",
    "radial/ilm/tokens.py",
    "tools/read_glyphs.py",
    *r.BIND,
    *(
        Path("equisymbol/coherent_reading") / k
        for k in ("installation.py", "restore.py", "reader.py", "bundle.py", "join.js")
    ),
    *(fi.E / k for k in ("write.py", "model.py", "runtime.py", "runs.py")),
    s.A.parent / "coherent-reading/browser.json",
    "docs/read-page.html",
]


def acquire(b, z, key):
    if not key:
        return fail("read", perf_counter(), "Image unavailable")
    raw = z.read(key + ".png")
    if c.digest(raw) != key:
        raise ValueError("Incorrect source image")
    with Image.open(BytesIO(raw)) as im:
        return b.acquire(im.copy())


def run_one(b, images, row):
    # Dictionary keys describe the computation. The reader and writer see only pixels.
    en, zh = (acquire(b, images, row[lang]["page"]) for lang in ("en", "zh"))
    output = b.write(en)
    record = dict(en=en, zh=zh, writing=output)
    for i in range(2):
        suffix = str(i)
        a, q = (acquire(b, images, row[lang]["questions"][i]) for lang in ("en", "zh"))
        local = dict(q_zh=q, q_en=a)
        local["page"] = b.through_page(en, output, q)
        for key, question in (("quote", q), ("english", a)):
            selected = b.answer(en, question)
            local[key + "_selection"] = selected
            local[key] = b.write(selected)
        local["published"] = b.answer(zh, q)
        record.update({k + suffix: v for k, v in local.items()})
    # A failed or capped stage does not remove any other route.
    for name, x in tuple(record.items()):
        if name in ("en", "zh", "writing") or name[:-1] in s.PATHS:
            again = b.reopen(x)
            if again is not None:
                record["reopen_" + name] = again
    return record


def save_run(b, document):
    counts = Counter()
    seen = set()
    observed = []

    def capture(f):
        with ZipFile(f, "w") as sink, ZipFile(s.file(document, r.IMAGES)) as images:
            for i, row in enumerate(s.rows(document, r.SOURCES)):
                result = run_one(b, images, row)
                outcomes = {}
                for label, piece in result.items():
                    if piece.packet and piece.identity not in seen:
                        sink.writestr(ZipInfo(piece.identity + ".eqr"), piece.packet)
                        seen.add(piece.identity)
                    outcomes[label] = piece.describe()
                    counts[piece.kind] += 1
                    counts["absent"] += int(piece.packet is None)
                    counts["incomplete"] += int(not piece.complete)
                    counts["reopened"] += int(label.startswith("reopen_"))
                observed.append(dict(group=row["group"], outcomes=outcomes))
                print(
                    i + 1,
                    document["articles"],
                    round(sum(x.elapsed for x in result.values()), 3),
                    flush=True,
                )

    address = c.install(s.W / INK, capture)
    assert len(observed) == document["articles"]
    return dict(
        files={INK: address, OUTPUT: c.rows(s.W / OUTPUT, observed)},
        unique=len(seen),
        counts=counts,
    )


def main(source, writer):
    from equisymbol.following_ink.runtime import Engine

    t, b = s.begin(
        "outputs",
        *BIND,
        c.check(s.path("reservation"), source),
        c.check(fi.path("browser"), writer),
        gpu=True,
    )
    reserved = s.read("reservation", source)
    release = fi.read("browser", writer)
    index = fi.file(release, INDEX)
    config = c.read(index)
    assert (
        config == release["spec"]
        and config["reader_browser"] == s.READER
        and config["reader"] == "coherent"
    )
    meter = fi.earlier.energy.energy()
    tick = perf_counter()
    with Reader() as scanner:
        assert scanner.patch == config["camera"]
        import torch

        assert torch.get_float32_matmul_precision() == "highest"
        pen = Engine.load(index=index, device="cuda", trial=True)
        restore = perf_counter() - tick
        info = save_run(Bridge(scanner, pen), reserved)
        spec = dict(
            eye=scanner.patch,
            base=scanner.model,
            weights=pen.sha,
            eligible=release["eligible"],
        )
    assert pen.sha == config["weights"] and spec["eligible"] == config["eligible"]
    s.finish(
        "outputs",
        t,
        b,
        board=meter,
        reservation=source,
        browser=writer,
        reader=s.READER,
        spec=spec,
        restore_s=restore,
        articles=reserved["articles"],
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
