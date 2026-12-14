"""Independent masks for the keep-or-cut gate. Do not read transcript targets."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
import orjson
from PIL import Image, ImageOps
import torch

from radial.stream_one_sign import DESIGN, EVIDENCE, project, measure
from radial.stream_folio import Glyph, png
from research.stream_legend import read, write, sha, ROOT
from research.emit_stream_inline import cpu, receipt

SEED = 8123211
HERE = ROOT / "open-print/one-sign"
BANK = HERE / "material"
OUT = EVIDENCE / "source.json"
HIST = ROOT / "heritage"
INVENTORY = Path("evidence/stream-v1/heritage/inventory.json")
DIALOGUE = Path("evidence/stream-v1/glyph-dialogue/panel.json")
KEY = ROOT / "glyph-dialogue/protected.json"
PARAGRAPHS = Path("evidence/stream-v1/open-print/sources.json")
ATLAS = Path("evidence/stream-v1/page-encoder/source.json")
FILES = {
    EVIDENCE / "design.md": DESIGN,
    INVENTORY: "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2",
    DIALOGUE: "a922b711b3fc6ab2add43186fc60b3d889271da0be295f21b467190f2da48ef0",
    PARAGRAPHS: "8d64ffa3f021a55d6f15515701fa861011bea6c03fc3934f9364e78a2ace44e9",
    ATLAS: "e7015ed425d7379b3bb28eb3db840d8fbae47b0e9a02950a754951062b3edc6b",
}
EXTRA = (
    "research/assemble_stream_one_sign.py",
    "radial/stream_one_sign.py",
    "radial/stream_atlas.py",
    "radial/stream_folio.py",
    "research/stream_dialogue_panel.py",
    "research/stream_visual_pretraining.py",
)
HISTORY = ("hanziyuan", "obimd", "evobc")
ORDER = (*HISTORY, "type")


def h(raw):
    return sha256(raw).hexdigest()


def sources():
    if not __debug__ or any(sha(p) != v for p, v in FILES.items()):
        raise ValueError("Changed material")
    assert sha(KEY) == read(DIALOGUE)["protected"]
    return {str(p): sha(p) for p in [*FILES, *EXTRA]}


def history(split):
    if split not in ("fit", "dev"):
        raise ValueError(split)
    record = read(INVENTORY)
    for ext in ("jsonl", "bits"):
        f = split + "." + ext
        assert sha(HIST / f) == record["files"][f]
    counts = Counter()
    with (HIST / (split + ".jsonl")).open("rb") as meta, (HIST / (split + ".bits")).open("rb") as stream:
        for i, line in enumerate(meta):
            row = orjson.loads(line)
            k, n = row["source"], row["size"]
            assert n in (128, 512) and row["offset"] == stream.tell()
            v = stream.read(n)
            assert h(v) == row["sha"]
            side = 32 if n == 128 else 64
            grey = 255 - np.unpackbits(np.frombuffer(v, dtype="u1")).reshape(side, side) * 255
            counts[k] += 1
            yield k, i, grey
        assert counts == record["counts"][split]["sources"] and not stream.read(1)


def paragraphs():
    manifest = read(PARAGRAPHS)
    f = ROOT / "open-print/roster/images.zip"
    assert sha(f) == manifest["pixels"]
    with ZipFile(f) as z:
        assert z.namelist() == manifest["images"] and len(z.namelist()) == 490
        for key in z.namelist():
            b = z.read(key)
            assert key == h(b)
            yield b


def illustrated():
    from research.stream_dialogue_panel import reader, views, portfolio, plane

    rows = read(KEY)
    assert len(rows) == len({r["family"] for r in rows}) == 256
    with reader() as shelf:
        for i, r in enumerate(rows):
            item = shelf.lookup(r["head"])
            assert item.group == r["family"]
            cells = views(shelf, portfolio(item))
            assert [g.digest for g in cells] == r["images"] and [plane(g) for g in cells] == r["planes"]
            assert len(cells) >= 2 and i == r["index"]
            yield i, cells[0].original(), cells[1].original()


def joint(a, b, vertical=False):
    """Complete panels at native resolution. No clipping, join along the short edge."""
    if vertical:
        w, h = max(a.width, b.width), a.height + b.height
        points = (((w - a.width) // 2, 0), ((w - b.width) // 2, a.height))
    else:
        w, h = a.width + b.width, max(a.height, b.height)
        points = ((0, (h - a.height) // 2), (a.width, (h - b.height) // 2))
    c = Image.new("RGBA", (w, h), "white")
    for v, x in zip((a, b), points, strict=True):
        c.paste(v, x)
    return c


def comparisons():
    # Family indices pair the two original drawings before any manipulations.
    for i, a, b in illustrated():
        c = joint(a, b)
        yield (
            "portfolio",
            i,
            {
                "first": a,
                "second": b,
                "horizontal": c,
                "square": c.resize((96, 96), Image.Resampling.LANCZOS),
            },
        )
    group = defaultdict(list)
    for k, i, gray in history("dev"):
        if len(group[k]) < 256:
            group[k].append(Image.fromarray(gray).convert("RGBA"))
    for k in HISTORY:
        assert len(group[k]) == 256
        for i in range(128):
            ab = group[k][2 * i : 2 * i + 2]
            c = joint(*ab)
            records = dict(
                first=ab[0],
                second=ab[1],
                horizontal=c,
                vertical=joint(*ab, vertical=True),
                square=c.resize((96, 96), Image.Resampling.LANCZOS),
            )
            for j, u in enumerate(ab):
                z = u.rotate(
                    (-8, 8)[j], resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white"
                )
                z = z.resize((67, 73), Image.Resampling.LANCZOS)
                r = ImageOps.expand(z, border=(7, 12, 16, 9), fill=(19, 85, 91, 0))
                records["changed" + str(j)] = r
            yield k, i, records


def panel(folder):
    via = []
    protected = set()
    with ZipFile(folder / "proof.zip", "x") as z:
        for k, i, v in comparisons():
            for kind, img in v.items():
                b = png(img)
                g = Glyph.from_image(img)
                a, r = project(img)
                d = h(a)
                protected.add(d)
                key = f"{len(via):04}.png"
                z.writestr(key, b)
                via.append(
                    dict(
                        group=k,
                        index=i,
                        view=kind,
                        key=key,
                        width=g.width,
                        height=g.height,
                        single=kind in ("first", "second", "changed0", "changed1"),
                        png=h(b),
                        rgba=g.digest,
                        plane=d,
                        ratio=float(r),
                    )
                )
    assert len(via) == 256 * 4 + 384 * 7
    for i, b in enumerate(paragraphs()):
        via.append(dict(group="paragraph", index=i, view="page", key=None, single=False, png=h(b)))
    write(folder / "panel.json", via)
    assert len(via) == 4202
    return via, protected


def typed():
    from research import stream_visual_pretraining as core

    job = read(ATLAS)
    assert sha(core.material.ATLAS) == job["bindings"][str(core.material.ATLAS)]
    for k in ("typed.safetensors", "fit.counts"):
        assert sha(core.MATERIAL / k) == job["files"][k]
    views = core.Images.load(torch.device("cpu"))
    counts = np.fromfile(core.MATERIAL / "fit.counts", dtype="<u8")
    indices = np.flatnonzero(counts[: core.EDGE])
    ids = views.lookup[torch.as_tensor(indices)].long()
    assert len(ids) == 48568 and int(ids.min()) >= 0
    bank = (
        (views.views(ids[None], "print", None)[0, :, 128:] * 255)
        .round()
        .byte()
        .numpy()
        .reshape(-1, 16, 16)
    )
    del views
    for k, tile in enumerate(bank):
        yield "type", k, 255 - tile


def remaining(folder, held, protected):
    from itertools import chain
    import gzip

    # Disjoint at the normalized margin-free measurement. This excludes even
    # collisions that differ in width/height, polarity or presentation colour.
    seen = set()
    raw = {r["rgba"] for r in held if "rgba" in r}
    counts = defaultdict(Counter)
    with (folder / "planes.u8").open("xb") as out, (folder / "index.u32").open("xb") as links, (
        folder / "membership.gz"
    ).open("xb") as z, gzip.GzipFile(fileobj=z, mode="wb", mtime=0) as log:
        for k, index, img in chain(history("fit"), typed()):
            a, r = measure(img)
            assert r == 0 and a.shape == (48, 48)
            token = h(a)
            bucket = int(token[:12], 16) % 20 == 0
            n = counts[k]
            n["available"] += 1
            if not a.any() or img.min() == img.max():
                tag = "empty"
            elif token in protected:
                tag = "held"
                if Glyph.from_image(Image.fromarray(img)).digest in raw:
                    n["original_match"] += 1
            elif token in seen:
                tag = "repeat"
            else:
                seen.add(token)
                tag = "cal" if bucket else "fit"
                out.write(a)
                links.write(np.asarray([ORDER.index(k), index, int(bucket)], dtype="<u4").tobytes())
            n[tag] += 1
            log.write(orjson.dumps([k, index, token, tag]) + b"\n")
    assert len(seen) == sum(n["fit"] + n["cal"] for n in counts.values())
    assert (folder / "planes.u8").stat().st_size == len(seen) * 2304
    return dict(counts)


def signs(pin, folder=BANK):
    if not pin or sha(OUT) != pin:
        raise ValueError("Missing split release")
    desc = read(OUT)
    assert desc["bindings"] == sources() and desc["seed"] == SEED
    assert all(sha(folder / f) == val for f, val in desc["files"].items())
    links = np.fromfile(folder / "index.u32", dtype="<u4").reshape(-1, 3)
    images = np.memmap(folder / "planes.u8", mode="r", dtype="u1", shape=(len(links), 48, 48))
    return images, links


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert pin == DESIGN and not OUT.exists() and not BANK.exists()
    bindings = sources()
    HERE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HERE) as z:
        folder = Path(z)
        panel_cases, keys = panel(folder)
        print("panel", len(panel_cases), len(keys), flush=True)
        kept = remaining(folder, panel_cases, keys)
        assert set(kept) == set(ORDER) and all(n["cal"] > 1 for n in kept.values())
        files = {x.name: sha(x) for x in sorted(folder.iterdir())}
        stats = receipt(cg, t)
        assert stats["seconds"] < 5400
        folder.rename(BANK)
        write(
            OUT,
            dict(
                design=pin,
                seed=SEED,
                bindings=bindings,
                counts=kept,
                eyes=len(keys),
                panel=Counter(r["group"] for r in panel_cases),
                files=files,
                cost=stats,
            ),
        )
        print("sources", sha(OUT), kept, stats, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
