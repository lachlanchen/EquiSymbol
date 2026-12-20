"""Read the complete visual collection into two complementary layers, once."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipInfo, ZipFile
import sys

import cv2
import numpy as np
import torch

from equisymbol.visual_dialogue import layout as l, ink
from research.visual_dialogue import common as c


E = c.BASE / "positioned"
W = c.HOME / "positioned"
R = Path("research/positioned")
RULE = "0e6b60809bd199e9a273cf38b5d44e8ec0c135811bfc2bb51fea6817bdf1757d"
LOCATE = c.BASE / "document-reading/locate.json"
PIN = "f83dd055f09c78e15fcf10719498a46701689f4175fc04b1b08354fa7beacd0b"
CODE = (
    c.M / "layout.py",
    R / "source.py",
    "equisymbol/located.py",
    "equisymbol/scan_pixels.py",
    "equisymbol/scan_vision.py",
    "equisymbol/visible_reply.py",
    "radial/stream_exchange.py",
    "radial/stream_tape.py",
)
PIECES = ("paper.png", "words.eqg", "positions.json")


def bind(pin):
    c.check(E / "protocol.md", RULE)
    d = c.read(LOCATE, PIN)
    assert d["parameters"] == 16205 and d["weights"] == l.CHECKSUM
    source = {
        **c.common(),
        **c.pins(CODE),
        str(LOCATE): PIN,
        str(l.WEIGHT): l.CHECKSUM,
        str(E / "protocol.md"): RULE,
        str(c.E / "panel.json"): pin,
    }
    c.verify(source)
    return source


def census(rows):
    types = defaultdict(set)
    for r in rows:
        for label, field in (("page", "page_rgb"), ("request", "question_rgb")):
            types[r[field]].add(f'{r["task"]}/{label}')
    assert len(types) == 1643
    return {k: sorted(v) for k, v in types.items()}


def recover(z, key):
    return l.Page.unpack({f: z.read(key + "/" + f) for f in PIECES})


def check(image, page):
    # This mask and the RGB sums are independent of Page.render.
    full = np.asarray(image)
    cover = np.zeros(full.shape[:2], bool)
    area = 0
    for p, cell in zip(page.places, page.words.cells, strict=True):
        x, y, r, b = p.box
        slab = full[y:b, x:r]
        assert np.array_equal(slab, np.asarray(cell.original())[:, :, :3])
        cover[y:b, x:r] = True
        area += (b - y) * (r - x)
    assert np.array_equal(page.render(), full)
    pieces = {v: page.render(v) for v in ("words", "paper")}
    for name, mask in (("words", cover), ("paper", ~cover)):
        assert np.array_equal(
            np.asarray(pieces[name]), np.where(mask[:, :, None], full, 255)
        )
    covered = int(cover.sum())
    energy = 255 - full
    return dict(
        pixels=cover.size,
        covered=covered,
        overlap=area - covered,
        contrast=int(energy.sum()),
        selected=int(energy[cover].sum()),
        n=len(page.words),
        layers={k: ink.visual_hash(v) for k, v in pieces.items()},
    )


def summary(records):
    keys = (
        "pixels",
        "covered",
        "overlap",
        "contrast",
        "selected",
        "n",
        "packed_bytes",
        "input_bytes",
        "detector_s",
        "pack_s",
        "recover_s",
    )
    totals = {k: sum(r[k] for r in records) for k in keys}
    totals.update(
        images=len(records),
        empty=sum(r["n"] == 0 for r in records),
        max_n=max(r["n"] for r in records),
        fraction=totals["covered"] / totals["pixels"],
        fraction_ink=totals["selected"] / totals["contrast"]
        if totals["contrast"]
        else None,
    )
    return totals


def aggregated(rows):
    sections = defaultdict(list)
    for row in rows:
        sections["all"].append(row)
        for f in row["roles"]:
            sections[f].append(row)
    return {k: summary(group) for k, group in sections.items()}


def verify(rows, path, types, archive):
    buckets = Counter()
    with ZipFile(path) as z, ZipFile(archive) as photos:
        assert set(photos.namelist()) == {h + ".png" for h in types}
        assert len(z.infolist()) == len(types) * len(PIECES)
        for h in sorted(types):
            row = rows[h]
            assert row["source"] == h and row["roles"] == types[h]
            page = recover(z, h)
            src = ink.photo(photos.read(h + ".png"))
            assert ink.visual_hash(src) == h
            details = check(src, page)
            assert details == {k: row[k] for k in details}
            buckets.update(images=1, words=details["n"])
    return buckets


def build(pin):
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 8 << 30
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    dest = E / "streams.json"
    target = W / "layers"
    if target.exists() or dest.exists():
        raise FileExistsError(target)
    bindings = bind(pin)
    roles = census(c.roster(pin))
    archive = c.frames(pin)
    born = perf_counter()
    net = l.detector()
    load_s = perf_counter() - born
    rows = []
    W.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=W) as workspace:
        folder = Path(workspace) / "outputs"
        folder.mkdir()
        data = folder / "layers.zip"
        with ZipFile(archive) as photos, ZipFile(data, "w") as z:
            for h, uses in roles.items():
                png = photos.read(h + ".png")
                img = ink.photo(png)
                assert ink.visual_hash(img) == h
                t0 = perf_counter()
                page = l.read(net, img)
                t1 = perf_counter()
                payload = page.pack()
                t2 = perf_counter()
                out = l.Page.unpack(payload)
                t3 = perf_counter()
                assert out == page
                for name, raw in payload.items():
                    z.writestr(ZipInfo(h + "/" + name), raw)
                costs = dict(detector_s=t1 - t0, pack_s=t2 - t1, recover_s=t3 - t2)
                rows.append(
                    dict(
                        source=h,
                        roles=uses,
                        input_bytes=len(png),
                        packed_bytes=sum(map(len, payload.values())),
                        parts={k: c.digest(v) for k, v in payload.items()},
                        **costs,
                        **check(img, out),
                    )
                )
                if len(rows) % 64 == 0 or len(rows) == len(roles):
                    print(
                        "separate",
                        len(rows),
                        len(page.words),
                        round(c.cost(t)["wall_s"], 2),
                        flush=True,
                    )
        stats = aggregated(rows)
        index = folder / "index.jsonl.gz"
        table = c.rows(index, rows)
        replay = list(c.consume(index, table))
        assert replay == rows
        check_again = verify({row["source"]: row for row in rows}, data, roles, archive)
        assert check_again["words"] == stats["all"]["n"]
        c.verify(bindings)
        files = c.pins([data, index])
        receipt = dict(
            bindings=bindings,
            panel=pin,
            counts=stats,
            replay=check_again,
            detector_load_s=load_s,
            parameters=sum(t.numel() for t in net.parameters()),
            weight_bytes=l.WEIGHT.stat().st_size,
            files={Path(k).name: v for k, v in files.items()},
            zip_bytes=data.stat().st_size,
            cost=c.cost(t),
        )
        folder.rename(target)
    print("layers", c.save(dest, receipt), flush=True)


def release(pin):
    spec = c.read(E / "streams.json", pin)
    assert spec["bindings"] == bind(spec["panel"])
    folder = W / "layers"
    rows = list(c.consume(folder / "index.jsonl.gz", spec["files"]["index.jsonl.gz"]))
    assert aggregated(rows) == spec["counts"]
    return spec, rows, c.check(folder / "layers.zip", spec["files"]["layers.zip"])


if __name__ == "__main__":
    build(*sys.argv[1:])
