"""Common receipts. Only summaries and hashes leave this workstation."""

import os
from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image
from research.reading_on import study as o
from research.reading_on.study import c as c
from research.reading_on import release
from radial.stream_folio import png

A = c.BASE / "reading-paper"
W = c.HOME / "reading-paper"
R = Path("research/reading_paper")
NAME = "ab7f8f177f0142fd6f592169c6cf22569180b13897f2abfe10b7164642cf69a5"
SOURCES = "ccd9cfd7bffe01673598554953bef02736edd26d4454d5f81afe3ecfe61f23b4"
SCENES = ("anonymous", "legacy", "registered")
FIELDS = ("source", "question")
SAMPLES = 64
TAPES = 32
SEED = 512294


def path(stage):
    return A / (stage + ".json")


def start(stage, *paths, gpu=False):
    t = c.start()
    assert not path(stage).exists()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= ((16 if gpu else 11) << 30)
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and W.stat().st_mode & 0o077 == 0
    )
    c.check(A / "protocol.md", NAME)
    c.check(o.path("roster"), SOURCES)
    theory = Path("research/formal/ReadingPaper.lean")
    c.check(theory, c.read(path("kernel"))["modules"][str(theory)]["source"])
    return t, c.common() | c.pins(
        [
            A / "protocol.md",
            path("kernel"),
            theory,
            R / "study.py",
            R / "__init__.py",
            o.path("roster"),
            o.R / "study.py",
            *release.INTERNAL,
            *[
                o.S / name
                for name in (
                    "print_grid.cpp",
                    "print_grid.py",
                    "pigment.py",
                    "lens.py",
                    "live.py",
                    "model.py",
                    "canvas.py",
                )
            ],
            "equisymbol/leaf/__init__.py",
            "radial/stream_folio.py",
            *paths,
        ]
    )


def read(stage, pin):
    meta = c.read(path(stage), pin)
    assert meta["stage"] == stage and meta["bindings"][str(A / "protocol.md")] == NAME
    c.verify(meta["bindings"])
    return meta


def publish(stage, t, bound, **fields):
    c.verify(bound)
    pin = c.save(
        path(stage), dict(stage=stage, cost=c.cost(t), bindings=bound, **fields)
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def file(meta, name):
    return c.check(W / name, meta["files"][name])


def unpack(audit):
    count = o.read("recount", audit)
    result = o.read("result", count["result"])
    seal = o.read("seal", result["seal"])
    written = o.read("write", seal["write"])
    assert count["matched"] and seal["roster"] == written["roster"] == SOURCES
    roster = o.read("roster", SOURCES)
    assert roster["panels"] == dict(historic=571, additional=512)
    table = np.load(o.file(roster, "tiles.npy"), allow_pickle=False)
    assert table.shape == (10999, 128)
    return roster, table, written, seal


def paired(roster, written):
    counts = {panel: 0 for panel in o.PANELS}
    for (key, p, q), row in zip(
        release.views(roster), o.content(written, "decisions.gz"), strict=True
    ):
        assert row["input"] == key
        if key["mode"] == "normal":
            k = key["panel"]
            assert key["i"] == counts[k]
            counts[k] += 1
            r = row["arms"]["follow"]
            yield (
                key,
                p,
                q,
                dict(display=r["display"], stop=r["stop"], length=r["length"]),
            )
    assert counts == roster["panels"]


def image(blob):
    with Image.open(BytesIO(blob)) as im:
        return im.copy()


def coloured(raw):
    rng = np.random.default_rng(int.from_bytes(bytes.fromhex(c.digest(raw))[:8], "big"))
    w = int(rng.integers(13, 34))
    leading = int(rng.integers(1, 16))
    left, top, right, bottom = map(int, rng.integers(4, 38, 4))
    paper = rng.integers(222, 256, 3).tolist()
    sheet = np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(-1, 32, 32)
    n = len(sheet)
    rows = (n + w - 1) // w
    picture = np.empty(
        (
            top + bottom + rows * 32 + (rows - 1) * leading,
            left + right + 32 * min(n, w),
            3,
        ),
        np.uint8,
    )
    picture[:] = paper
    colors = rng.integers(0, 103, (n, 3))
    boxes = []
    for i, (mark, ink) in enumerate(zip(sheet, colors, strict=True)):
        x = left + 32 * (i % w)
        y = top + (32 + leading) * (i // w)
        picture[y : y + 32, x : x + 32][mark.astype(bool)] = ink
        boxes.append((x, y, x + 32, y + 32))
    return png(Image.fromarray(picture)), tuple(boxes)


def display(raw, kind):
    if kind == "colour":
        return coloured(raw)
    assert kind == "plain"
    return release.emit(raw)[1:]
