"""Enroll the unlabelled runs. Keep pixel sources and geometry in separate local files."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
from zipfile import ZipFile, ZipInfo
import numpy as np
from PIL import Image

from radial.stream_folio import png, Glyph
from radial.stream_one_sign import original, measure, project
from radial.stream_run_camera import LIMIT
from research import emit_stream_ink_crossings as previous, review_stream_plates as plates
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

base = previous.panel
layout = base.layout
sign = base.sign
SEED = 8123418
RULE = "50df3d6c0a314180356ab5a2b6b589c614693c35f7777fa11a8076bf3fa32e97"
CALIBRATION = "ab95b13d00876e91fba89d4afb190e653f834780932c7cf135623d9b88ef915e"
LAYOUT = "7f21362631f2fa3800064ac6ea389c05c0467b9853c4778fcf953fc5f0f59763"
EARLIER = "fd5973c6eab7e690cca9152f8dcc890000bdea46efc43699e1dc4484b02cee1e"
PLATES = "cfabb29f9ccb2acc69eee4f1b3e94209f5006203b857bf04a330d63550390f5f"
PUB = base.PUB / "runs"
DIR = base.HERE / "runs"
DATA = DIR / "inputs"
OUT = PUB / "source.json"
HERE = "research/assemble_stream_runs.py"


def bind(pin):
    if pin != RULE or sha(PUB / "design.md") != RULE or not __debug__:
        raise ValueError("Use the original design")
    for path, h in [
        (base.OUT, CALIBRATION),
        (layout.OUT, LAYOUT),
        (base.PUB / "result.json", EARLIER),
        (sign.OUT, layout.FIRST),
        (plates.INDEX, PLATES),
    ]:
        if sha(path) != h:
            raise ValueError(path)
    return dict(
        rule=RULE,
        calibration=CALIBRATION,
        layout=LAYOUT,
        earlier=EARLIER,
        book_labels=PLATES,
        singles=layout.FIRST,
        seed=SEED,
        files={
            p: sha(p)
            for p in [
                HERE,
                "research/review_stream_plates.py",
                "research/stream_plate_sources.py",
                "research/assemble_stream_one_sign.py",
                "research/emit_stream_ink_crossings.py",
                "research/reserve_stream_sign_layout.py",
                "radial/stream_one_sign.py",
                "radial/stream_run_camera.py",
                "radial/stream_folio.py",
                "tests/test_stream_run_camera.py",
            ]
        },
    )


def scans(part):
    """Group by a shared cross-axis coordinate. Split on along-axis overlap."""
    if part not in ("fit", "dev"):
        raise ValueError("Reserved partition")
    for row, marks in plates.marked_sources(part, PLATES):
        photo = plates.acquire(row)
        vertical = any(m["kind"] == "column" for m in marks)
        assert all((m["kind"] == "column") == vertical for m in marks)

        def transform(b):
            x, y, r, t = b
            return [y, x, t, r] if vertical else [x, y, r, t]

        lines = []
        for box in sorted([transform(m["box"]) for m in marks], key=lambda a: (a[1], a[0])):
            found = [
                ln for ln in lines if max(q[1] for q in ln) < box[3] and min(q[3] for q in ln) > box[1]
            ]
            if found:
                found[0].append(box)
            else:
                lines.append([box])
        group = 0

        def chunks(line):
            b = []
            for item in sorted(line):
                if len(b) == LIMIT or (b and item[0] < b[-1][2]):
                    yield b
                    b = []
                b.append(item)
            if b:
                yield b

        for line in lines:
            for chunk in chunks(line):
                if len(chunk) < 2:
                    continue
                boxes = [transform(a) for a in chunk]
                x = max(0, min(a[0] for a in boxes) - 5)
                y = max(0, min(a[1] for a in boxes) - 5)
                r = min(photo.width, max(a[2] for a in boxes) + 5)
                t = min(photo.height, max(a[3] for a in boxes) + 5)
                q = dict(
                    kind="scan",
                    source=row["book"],
                    family=row["id"],
                    view=group,
                    ordinal=row["ordinal"],
                    vertical=vertical,
                    bounds=[x, y, r, t],
                    page=row["png"],
                )
                relative = [[u - x, v - y, a - x, d - y] for u, v, a, d in boxes]
                yield q, photo.crop((x, y, r, t)).convert("RGBA"), relative
                group += 1


def members(excluded, inventory):
    picked = defaultdict(list)
    seen = Counter()
    reject = Counter()
    for k, i, g in sign.history("dev"):
        seen[k] += 1
        if seen[k] <= 1024 or len(picked[k]) >= 768:
            continue
        ink = measure(g)[0]
        digest = sign.h(ink)
        if digest in excluded or not ink.any() or g.min() == g.max():
            reject[k] += 1
            continue
        excluded.add(digest)
        picked[k].append((i, Image.fromarray(g).convert("RGBA")))
    inventory.update(
        encountered=dict(seen), rejected=dict(reject), selected={k: len(picked[k]) for k in sign.HISTORY}
    )
    return picked


def pair(a, b, v):
    w, h = sign.joint(a, b, v).size
    if v:
        return [[0, 0, w, a.height], [0, a.height, w, h]]
    return [[0, 0, a.width, h], [a.width, 0, w, h]]


def lengths(total):
    j = 3
    while total >= 3:
        n = min(j, total)
        if 0 < total - n < 3:
            n = min(total, LIMIT)
            if n == LIMIT and total - n in (1, 2):
                n = total - 3
        yield n
        total -= n
        j = j + 1 if j < LIMIT else 3
    assert total == 0


def unequal(items, v, rng):
    """Whole signs, each with its own aspect, scale and baseline."""
    width = 78
    offset = int(rng.integers(0, 12))
    ops = []
    boxes = []
    for i, (_, im) in enumerate(items):
        extent = int(rng.integers(30, 58) if i % 2 == 0 else rng.integers(66, 106))
        cross = int(rng.integers(42, width + 1))
        start = int(rng.integers(0, width - cross + 1))
        x, y = (start, offset) if v else (offset, start)
        u, t = (cross, extent) if v else (extent, cross)
        ops.append((im.resize((u, t), Image.Resampling.LANCZOS), (x, y)))
        boxes.append([x, y, x + u, y + t])
        offset += extent + int(rng.integers(0, 22))
    page = Image.new("RGBA", (width, offset) if v else (offset, width), (23, 71, 190, 0))
    for im, xy in ops:
        page.paste(im, xy)
    return page, boxes


def panels(picked):
    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    for k in sign.HISTORY:
        src = picked[k]
        take = min(len(src) // 2, 128)
        for j in range(take):
            (i, a), (s, b) = src[2 * j : 2 * j + 2]
            meta = dict(source=k, family=f"{k}/{j}")
            for addr, im in ((i, a), (s, b)):
                yield (
                    dict(meta, kind="one", members=[addr], view=addr, vertical=False),
                    im,
                    [[0, 0, *im.size]],
                )
            for v in (False, True):
                row = dict(meta, members=[i, s], vertical=v, view=int(v))
                full = sign.joint(a, b, v)
                yield dict(row, kind="pair"), full, pair(a, b, v)
                assert a.size == b.size
                square = full.resize((96, 96), Image.Resampling.LANCZOS)
                yield (
                    dict(row, kind="squeezed"),
                    square,
                    ([[0, 0, 96, 48], [0, 48, 96, 96]] if v else [[0, 0, 48, 96], [48, 0, 96, 96]]),
                )
        p = 256
        if len(src) >= p + 3:
            for g, n in enumerate(lengths(len(src) - p)):
                items = src[p : p + n]
                for v in (False, True):
                    im, boxes = unequal(items, v, rng)
                    yield (
                        dict(
                            kind="long",
                            source=k,
                            family=f"{k}/long/{g}",
                            view=int(v),
                            members=[i for i, _ in items],
                            vertical=v,
                        ),
                        im,
                        boxes,
                    )
                p += n
            assert p == len(src)
    for j, a, b in sign.illustrated():
        for v in (False, True):
            yield (
                dict(
                    kind="portfolio",
                    source="illustrated",
                    family=f"illustrated/{j}",
                    index=j,
                    vertical=v,
                    view=int(v),
                ),
                sign.joint(a, b, v),
                pair(a, b, v),
            )
    yield from scans("dev")


def controls():
    for group, j, b in previous.images():
        if group == "layout" and 3712 <= j < 4202:
            yield "paragraph", j, b
        elif group == "layout" and 8230 - 956 <= j < 8230:
            yield "book", j, b
        elif group == "facsimile":
            yield "page", j, b


def main(pin):
    start = perf_counter()
    cg = cpu()
    binding = bind(pin)
    if OUT.exists() or DATA.exists():
        raise FileExistsError("Preserve the original")
    base.restore(CALIBRATION)
    layout.check(LAYOUT)
    planes, _ = sign.signs(layout.FIRST)
    blocked = {sign.h(plane) for plane in planes}
    blocked.update(sign.h(project(original(b))[0]) for _, _, b in base.fired.inputs())
    blocked.update(r["plane"] for r in read(base.HERE / "new.json"))
    inv = {"exclude": len(blocked)}
    chosen = members(blocked, inv)
    del blocked
    DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DIR) as name:
        folder = Path(name) / "inputs"
        folder.mkdir()
        ink, truth = [], []
        with ZipFile(folder / "images.zip", "x") as z:
            for j, (record, image, boxes) in enumerate(panels(chosen)):
                data = png(image)
                entry = f"{j:05}.png"
                assert original(data).tobytes() == image.tobytes()
                ink.append(
                    dict(
                        id=j,
                        source=sign.h(data),
                        entry=entry,
                        size=image.size,
                        rgba=Glyph.from_image(image).digest,
                    )
                )
                truth.append(dict(id=j, **record, boxes=boxes))
                z.writestr(ZipInfo(entry), data)
        checks = []
        for group, i, b in controls():
            checks.append(dict(id=len(checks), source=sign.h(b), origin=group, index=i))
        assert Counter(r["origin"] for r in checks) == dict(paragraph=490, book=956, page=312)
        counts = Counter(r["kind"] + "/" + r["source"] for r in truth)
        print(inv, counts, flush=True)
        save_rows(folder / "rows.jsonl.gz", ink)
        save_rows(folder / "bounds.jsonl.gz", truth)
        save_rows(folder / "controls.jsonl.gz", checks)
        files = {p.name: sha(p) for p in sorted(folder.iterdir())}
        assert binding == bind(pin)
        folder.rename(DATA)
        write(
            OUT,
            dict(
                bindings=binding,
                sources=inv,
                cases=len(ink),
                categories=counts,
                controls=len(checks),
                files=files,
                cost=receipt(cg, start),
            ),
        )
        print(OUT, sha(OUT))


def restore(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Require external source seal")
    r = read(OUT)
    assert r["bindings"] == bind(RULE)
    for f, h in r["files"].items():
        assert sha(DATA / f) == h
    return r


def inputs(pin):
    r = restore(pin)
    with ZipFile(DATA / "images.zip") as z:
        assert len(z.namelist()) == r["cases"]
        for i, q in enumerate(load_rows(DATA / "rows.jsonl.gz", r["files"]["rows.jsonl.gz"])):
            data = z.read(q["entry"])
            assert q["id"] == i and sign.h(data) == q["source"]
            yield q, data


if __name__ == "__main__":
    main(*sys.argv[1:])
