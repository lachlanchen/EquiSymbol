"""Append an unnamed population. Publish aggregate counts and hashes only."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np
from PIL import Image
from radial import stream_mark_pitch as pitch
from radial.stream_folio import png, Glyph
from radial.stream_one_sign import original
from research import reserve_stream_axis as prev, stream_oracle_data as src
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

PUBLIC = prev.PUBLIC / "pitch"
PRIVATE = prev.PRIVATE / "pitch"
OUT = PUBLIC / "inputs.json"
DATA = PRIVATE / "inputs"
PLAN = "2149efbe6caeba3c5a6db458531db2b1d23b2fe092d4126dc6eebfa8d7b95e4f"
ORACLE = "affed90cc91fd6e28abc0a828eab8b94bb53123888383e5ef8eea7ae9ebf6bb3"
BASE = "469471898c9367d79b4e244d372fc3bcbc9ba5d62e7ed34f0457afe2195d63c6"
PAST = "666cf89da78889410aa41f41428d69fe583a152bf7f1fdf56f9172f71e7ea95f"
MODEL = "724308459d41dfa17739042a8331e9514180451c4dd69e4389c662812503c267"
CLAIM = "f68d9fbb7cd758effb5f71f5975d7bb285b9887de7b619088152a83689cd6eda"
CODE = (
    "research/reserve_stream_pitch.py",
    "radial/stream_mark_pitch.py",
    "tests/test_stream_mark_pitch.py",
    "radial/stream_mark_line.py",
    "radial/stream_run_camera.py",
    "radial/stream_ink_crossings.py",
    "research/assemble_stream_runs.py",
    "research/reserve_stream_axis.py",
    "research/stream_oracle_data.py",
)
SETS = ("repeat", "additional", "unassigned")
old = prev.roster


def bindings():
    if not __debug__:
        raise RuntimeError("Use assertions")
    assert tuple(pitch.METHODS) == ("checked", "margin", "resolution", "pitch")
    for f, k in [
        (PUBLIC / "protocol.md", PLAN),
        (src.SOURCES, ORACLE),
        (prev.SOURCE, BASE),
        (prev.PUBLIC / "freeze.json", PAST),
        (prev.PUBLIC / "fit.json", MODEL),
        (prev.PUBLIC / "result.json", CLAIM),
    ]:
        if sha(f) != k:
            raise ValueError(f)
    return dict(
        protocol=PLAN,
        prior=CLAIM,
        fit=MODEL,
        oracle=ORACLE,
        original=prev.old.SOURCES,
        additional=BASE,
        emitted=PAST,
        files={f: sha(f) for f in CODE},
    )


def panels(xs):
    rng = np.random.Generator(np.random.PCG64(8123421))
    for j in range(0, 512, 2):
        pair = xs[j : j + 2]
        a, b = (q[1] for q in pair)
        anchor = dict(source="unassigned", family=f"unassigned/{j//2}")
        for addr, im in pair:
            yield (
                dict(anchor, kind="one", members=[addr], view=addr, vertical=False),
                im,
                [[0, 0, *im.size]],
            )
        for v in (False, True):
            meta = dict(anchor, members=[j, j + 1], vertical=v, view=int(v))
            im = prev.sign.joint(a, b, v)
            yield dict(meta, kind="pair"), im, old.pair(a, b, v)
            square = im.resize((96, 96), Image.Resampling.LANCZOS)
            bounds = [[0, 0, 96, 48], [0, 48, 96, 96]] if v else [[0, 0, 48, 96], [48, 0, 96, 96]]
            yield dict(meta, kind="squeezed"), square, bounds
    start = 512
    for g, n in enumerate(old.lengths(512)):
        group = xs[start : start + n]
        for v in (False, True):
            im, boxes = old.unequal(group, v, rng)
            yield (
                dict(
                    kind="long",
                    source="unassigned",
                    family=f"unassigned/long/{g}",
                    members=[i for i, _ in group],
                    vertical=v,
                    view=int(v),
                ),
                im,
                boxes,
            )
        start += n
    assert start == 1024


def main(plan):
    start = perf_counter()
    cg = cpu()
    if plan != PLAN or OUT.exists() or DATA.exists():
        raise ValueError("Check the registration or existing source")
    binding = bindings()
    xs = src.rasters("unassigned", ORACLE)
    assert len(xs) == 1024 and len({prev.sign.h(row.tobytes()) for row in xs}) == 1024
    figures = [(i, Image.fromarray(255 - row).convert("RGBA")) for i, row in enumerate(xs)]
    # Survey any overlap with previous raw segmentation panels, including single images.
    past = set()
    for root, meta in [(old.DATA, old.restore(prev.old.SOURCES)), (prev.DATA, prev.verify(BASE))]:
        past.update(r["rgba"] for r in load_rows(root / "rows.jsonl.gz", meta["files"]["rows.jsonl.gz"]))
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PRIVATE) as folder:
        d = Path(folder) / "inputs"
        d.mkdir()
        ink, truth = [], []
        with ZipFile(d / "images.zip", "x") as z:
            for j, (meta, im, boxes) in enumerate(panels(figures)):
                data = png(im)
                assert original(data).tobytes() == im.tobytes()
                e = f"{j:05}.png"
                ink.append(
                    dict(
                        id=j,
                        source=prev.sign.h(data),
                        entry=e,
                        size=im.size,
                        rgba=Glyph.from_image(im).digest,
                    )
                )
                truth.append(dict(id=j, **meta, boxes=boxes))
                z.writestr(ZipInfo(e), data)
        assert len({q["rgba"] for q in ink}) == len(ink)
        overlap = sum(q["rgba"] in past for q in ink)
        if overlap:
            raise ValueError("Previous identical images")
        save_rows(d / "rows.jsonl.gz", ink)
        save_rows(d / "bounds.jsonl.gz", truth)
        counts = Counter(r["kind"] for r in truth)
        files = {p.name: sha(p) for p in d.iterdir()}
        d.rename(DATA)
    write(
        OUT,
        dict(
            bindings=binding,
            cases=len(ink),
            unique_inputs=len(xs),
            overlap=overlap,
            classes=counts,
            files=files,
            cost=receipt(cg, start),
        ),
    )
    print(dict(counts), sha(OUT))


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Expected external input digest")
    x = read(OUT)
    if x["bindings"] != bindings() or {p.name: sha(p) for p in DATA.iterdir()} != x["files"]:
        raise ValueError("Damaged enrollment")
    return x


def inputs(cohort, pin):
    meta = verify(pin)
    if cohort == "repeat":
        yield from old.inputs(prev.old.SOURCES)
    elif cohort == "additional":
        yield from prev.inputs(BASE)
    elif cohort == "unassigned":
        with ZipFile(DATA / "images.zip") as z:
            assert len(z.namelist()) == meta["cases"]
            for i, r in enumerate(load_rows(DATA / "rows.jsonl.gz", meta["files"]["rows.jsonl.gz"])):
                b = z.read(r["entry"])
                assert r["id"] == i and prev.sign.h(b) == r["source"]
                yield r, b
    else:
        raise ValueError(cohort)


if __name__ == "__main__":
    main(*sys.argv[1:])
