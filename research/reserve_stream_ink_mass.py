"""Recover a second panel of distinct undeciphered marks in the published source order."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys

import numpy as np
import orjson
from PIL import Image
from radial.stream_folio import png, Glyph
from radial.stream_one_sign import original
from research import reserve_stream_pitch as base, prepare_stream_oracle as edition
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

src = base.src
PUBLIC = base.PUBLIC / "mass"
PRIVATE = base.PRIVATE / "mass"
OUT = PUBLIC / "inputs.json"
DATA = PRIVATE / "inputs"
PLAN = "117e697fd21212e91e69f98469be099d828a82c4eeed67efab53b52843cff43b"
BEFORE = "09061454df94aed8ebef232473aca432edf9787d8169fb8900dbea7eccc02f81"
OUTPUTS = "4f1763f2fdc5221ad1effbd6aff1ee87c9739ab7e8f6ff569e266d7a0033c52c"
DECISION = "b41844c190ffadf082cc482d63e68e82c6b92153c1d75374e5148613ffa664a2"
SETS = (*base.SETS, "extension")
BIND = (
    "research/reserve_stream_ink_mass.py",
    "research/reserve_stream_pitch.py",
    "research/prepare_stream_oracle.py",
    "research/stream_oracle_data.py",
    "research/assemble_stream_runs.py",
)


def bindings():
    if (
        not __debug__
        or sha(PUBLIC / "protocol.md") != PLAN
        or sha(base.OUT) != BEFORE
        or sha(base.PUBLIC / "freeze.json") != OUTPUTS
        or sha(base.PUBLIC / "result.json") != DECISION
    ):
        raise ValueError("Unverified earlier release")
    return dict(
        plan=PLAN,
        prior=DECISION,
        replies=OUTPUTS,
        sources=BEFORE,
        oracle=base.ORACLE,
        files={k: sha(k) for k in BIND},
    )


def select():
    record = src.authorize(base.ORACLE)
    _, old, _, _ = edition.prior()
    seen = {src.digest(k) for k in old}
    blocked = len(seen)
    previous = []
    for tag in src.NAMES:
        file = tag + ".jsonl"
        p = src.LOCAL / file
        assert sha(p) == record["files"][file]
        with p.open("rb") as f:
            for line in f:
                row = orjson.loads(line)
                if tag == "unassigned":
                    previous.append(row)
                else:
                    seen.add(row["outline"])
    assert len(previous) == 1024
    held_path = src.LOCAL / "unassigned.u8"
    assert sha(held_path) == record["files"]["unassigned.u8"]
    past = np.fromfile(held_path, dtype=np.uint8).reshape(1024, src.H, src.H)
    with ZipFile(src.LOCAL / "HUST-OBC.zip") as z:
        index = src.members(z)
        eligible = sorted(
            [k for k in index if k.startswith("HUST-OBC/undeciphered/")],
            key=lambda n: src.digest(n.encode()),
        )
        # Reproduce the exclusion set used by the original iterator, from the three
        # byte-authenticated normalized raster streams. The compact digest criterion
        # above and this direct binary check must agree on all 2048 admissions.
        exact = set(old)
        for tag in src.NAMES[:-1]:
            name = tag + ".u8"
            f = src.LOCAL / name
            assert sha(f) == record["files"][name]
            bank = np.memmap(
                f, mode="r", dtype=np.uint8, shape=(record["counts"][tag]["total"], src.H, src.H)
            )
            exact.update(src.outline(plane) for plane in bank)
        assert set(map(src.digest, exact)) == seen
        rows = []
        figures = []
        for j, (raster, bits) in enumerate(
            edition.examples(
                z,
                index,
                [(k, None) for k in eligible],
                "unassigned",
                defaultdict(list),
                rows,
                exact,
                2048,
            )
        ):
            line = rows[-1]
            assert line["outline"] not in seen and bits != edition.EMPTY
            seen.add(line["outline"])
            if j < 1024:
                assert np.array_equal(past[j], raster)
                assert all(previous[j][key] == value for key, value in line.items())
            else:
                figures.append((j - 1024, Image.fromarray(255 - raster).convert("RGBA")))
    if len(rows) != 2048 or len(figures) != 1024:
        raise ValueError("Insufficient new images")
    assert len({r["normalized"] for r in rows}) == 2048
    return figures, rows[1024:], blocked


def main(plan):
    t = perf_counter()
    cg = cpu()
    bind = bindings()
    if plan != PLAN or OUT.exists() or DATA.exists():
        raise ValueError("Check plan and previous reservation")
    figures, rows, blocked = select()
    earlier = set()
    for root, meta in (
        (base.old.DATA, base.old.restore(base.prev.old.SOURCES)),
        (base.prev.DATA, base.prev.verify(base.BASE)),
        (base.DATA, base.verify(BEFORE)),
    ):
        earlier.update(
            r["rgba"] for r in load_rows(root / "rows.jsonl.gz", meta["files"]["rows.jsonl.gz"])
        )
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PRIVATE) as name:
        d = Path(name) / "inputs"
        d.mkdir()
        u, v = [], []
        with ZipFile(d / "images.zip", "x") as z:
            for i, (meta, im, boxes) in enumerate(base.panels(figures)):
                blob = png(im)
                name = f"{i:05}.png"
                assert original(blob).tobytes() == im.tobytes()
                u.append(
                    dict(
                        id=i,
                        source=src.digest(blob),
                        entry=name,
                        size=im.size,
                        rgba=Glyph.from_image(im).digest,
                    )
                )
                v.append(dict(id=i, **meta, boxes=boxes))
                z.writestr(ZipInfo(name), blob)
        assert len({k["rgba"] for k in u}) == len(u) == 1724
        matches = sum(k["rgba"] in earlier for k in u)
        if matches:
            raise ValueError("Earlier page repeated")
        save_rows(d / "selection.jsonl.gz", rows)
        save_rows(d / "rows.jsonl.gz", u)
        save_rows(d / "bounds.jsonl.gz", v)
        files = {p.name: sha(p) for p in sorted(d.iterdir())}
        cost = receipt(cg, t)
        assert not cost["swap_bytes"] and cost["seconds"] < 5400 and bind == bindings()
        d.rename(DATA)
    report = dict(
        bindings=bind,
        old_heritage=blocked,
        matched_prior=1024,
        added=1024,
        overlap=matches,
        cases=len(u),
        classes=Counter(r["kind"] for r in v),
        files=files,
        cost=cost,
    )
    write(OUT, report)
    print(sha(OUT), report["classes"], cost)


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Require the complete independent roster")
    meta = read(OUT)
    if meta["bindings"] != bindings() or {p.name: sha(p) for p in DATA.iterdir()} != meta["files"]:
        raise ValueError("Changed receipts")
    return meta


def inputs(cohort, pin):
    meta = verify(pin)
    if cohort in base.SETS:
        yield from base.inputs(cohort, BEFORE)
    elif cohort == "extension":
        with ZipFile(DATA / "images.zip") as z:
            assert len(z.namelist()) == meta["cases"]
            for j, row in enumerate(load_rows(DATA / "rows.jsonl.gz", meta["files"]["rows.jsonl.gz"])):
                b = z.read(row["entry"])
                assert row["id"] == j and src.digest(b) == row["source"]
                yield row, b
    else:
        raise ValueError(cohort)


if __name__ == "__main__":
    main(*sys.argv[1:])
