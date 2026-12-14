"""Measure native contact sheets and typeset FIT pages through the actual camera."""

from __future__ import annotations
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from radial.stream_one_sign import measure, project, original
from radial.stream_folio import png, Glyph
from research import reserve_stream_neighbors as book, emit_stream_one_sign as previous
from research import prepare_stream_pages as pages, stream_visual_pretraining as images
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

sign = previous.source
RULE = "7015bfea7f529ab6a52ea3f5775f22d2d6869577e1be63371bf6a418ded5fee0"
PLAIN = "ed86981f6d88d7bc238548fe73721f4e33750fe93da7cd766e405fe8a22fb761"
FIRST = "dd08ab53dc55ef7065f3416365f7789595c476a326e345aa47c0685e0cf82d28"
BOOK = "fa0828eb86157de0716ed57b69d8f24d694dfa495eb4708381470f70d9958128"
ATLAS = "e7015ed425d7379b3bb28eb3db840d8fbae47b0e9a02950a754951062b3edc6b"
SEED = 8123319
PUB = sign.EVIDENCE / "layout"
HOME = sign.HERE / "layout"
MATERIAL = HOME / "measurements"
OUT = PUB / "source.json"
SCRIPT = "research/reserve_stream_sign_layout.py"
FONTS = [
    Path("/usr/share/fonts/opentype/noto") / f"Noto{s}CJK-{w}.ttc"
    for s in ["Serif", "Sans"]
    for w in ["Regular", "Bold"]
]
STYLES = ("horizontal", "vertical", "square", "steep")
FILES = (
    "new.zip",
    "new.json",
    "pairs.u8",
    "partners.u32",
    "aspects.f32",
    "pages.u8",
    "page_ids.json",
    "page_aspects.f32",
)


def bind(pin):
    if not __debug__ or pin != RULE or sha(PUB / "design.md") != pin:
        raise ValueError("Wrong single-sign study")
    assert sha(sign.OUT) == FIRST and sha(previous.OUT) == PLAIN
    assert sha(book.OUT) == BOOK and sha(pages.SOURCE) == ATLAS
    return dict(
        first=FIRST,
        predictions=PLAIN,
        books=BOOK,
        atlas=ATLAS,
        rule=pin,
        files={
            str(p): sha(p)
            for p in [
                SCRIPT,
                book.HERE,
                "radial/stream_one_sign.py",
                "radial/stream_atlas.py",
                "research/emit_stream_one_sign.py",
                "research/stream_visual_pretraining.py",
                *FONTS,
            ]
        },
    )


def changed(im, j):
    z = im.rotate((-8, 8)[j], resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white")
    return ImageOps.expand(
        z.resize((67, 73), Image.Resampling.LANCZOS), border=(7, 12, 16, 9), fill=(19, 85, 91, 0)
    )


def views(u, v):
    for k, img in zip(("first", "second"), (u, v), strict=True):
        yield k, img
    h = sign.joint(u, v)
    t = sign.joint(u, v, True)
    yield "horizontal", h
    yield "vertical", t
    yield "square", h.resize((96, 96), Image.Resampling.LANCZOS)
    yield "steep", t.resize((96, 96), Image.Resampling.LANCZOS)
    yield "changed0", changed(u, 0)
    yield "changed1", changed(v, 1)


def protected(folder, planes):
    used = {sign.h(a) for a in planes}
    assert len(used) == len(planes)
    blocked = set()
    for _, raw in previous.inputs():
        blocked.add(sign.h(project(original(raw))[0]))
    for _, raw in book.pictures(BOOK):
        blocked.add(sign.h(project(original(raw))[0]))
    before = len(blocked)
    old_hits = len(blocked & used)
    if old_hits:
        raise ValueError("Old single plane collides with a challenge")
    grouped = defaultdict(list)
    reject = Counter()
    count = Counter()
    for name, index, gray in sign.history("dev"):
        count[name] += 1
        if count[name] <= 256 or len(grouped[name]) == 256:
            continue
        g = sign.h(measure(gray)[0])
        if g in used or g in blocked:
            reject[name] += 1
            continue
        blocked.add(g)
        grouped[name].append((index, Image.fromarray(gray).convert("RGBA")))
    extra = []
    exposure = Counter()
    with ZipFile(folder / "new.zip", "x") as z:
        for k in sign.HISTORY:
            q = grouped[k]
            for j in range(len(q) // 2):
                a, u = q[2 * j]
                b, v = q[2 * j + 1]
                for label, im in views(u, v):
                    plane = sign.h(project(im)[0])
                    if plane in used:
                        exposure[k + "/" + label] += 1
                    blocked.add(plane)
                    raw = png(im)
                    name = f"{len(extra):04}.png"
                    z.writestr(name, raw)
                    extra.append(
                        dict(
                            file=name,
                            group=k,
                            index=j,
                            indices=[a, b],
                            view=label,
                            single=label in ("first", "second", "changed0", "changed1"),
                            png=sign.h(raw),
                            plane=plane,
                            rgba=Glyph.from_image(im).digest,
                        )
                    )
    write(folder / "new.json", extra)
    info = dict(
        earlier_distinct=before,
        available=count,
        duplicates=reject,
        extra=len(extra),
        retained={k: len(v) for k, v in grouped.items()},
        nested_plane_hits=exposure,
        total_distinct=len(blocked),
        old_hits=old_hits,
    )
    print("challenge", info, flush=True)
    return blocked, info


def recover(links, planes):
    from itertools import chain

    sign_set = []
    for k, i, im in chain(sign.history("fit"), sign.typed()):
        if len(sign_set) < len(links):
            source, index, _ = links[len(sign_set)]
            if sign.ORDER[source] == k and i == index:
                assert im.ndim == 2 and im.shape[0] == im.shape[1]
                assert np.array_equal(measure(im)[0], planes[len(sign_set)])
                sign_set.append(im.copy())
    if len(sign_set) != len(links):
        raise ValueError("Historical source gap")
    return sign_set


def partners(links):
    r = np.random.Generator(np.random.PCG64(SEED))
    nxt = np.zeros((2, len(links)), dtype="<u4")
    for k in range(len(sign.ORDER)):
        for group in range(2):
            same = np.flatnonzero((links[:, 0] == k) & (links[:, 2] == group))
            r.shuffle(same)
            shifts = r.choice(len(same) - 1, 2, replace=False) + 1
            for i, step in enumerate(shifts):
                nxt[i, same] = np.roll(same, int(step))
    assert (nxt[0] != nxt[1]).all()
    assert (nxt != np.arange(len(links))).all()
    for subset in nxt:
        assert np.array_equal(links[subset][:, [0, 2]], links[:, [0, 2]])
    return nxt


def pair(a, b, vertical, squeezed):
    if a.shape != b.shape:
        raise ValueError("Need the same historical size")
    picture = np.concatenate((a, b), axis=0 if vertical else 1)
    if squeezed:
        picture = np.asarray(Image.fromarray(picture).resize((96, 96), Image.Resampling.LANCZOS))
    return measure(picture)


def contacts(folder, links, figures, blocked):
    cor = Counter()
    nxt = partners(links)
    positions = np.stack([nxt[i // 2] for i in range(4)])
    ratios = np.empty(positions.shape, dtype="<f4")
    with (folder / "pairs.u8").open("xb") as b:
        for j in range(4):
            for i, mark in enumerate(figures):
                p = int(positions[j, i])
                plane, r = pair(mark, figures[p], j % 2 == 1, j >= 2)
                for attempt in range(32):
                    if sign.h(plane) not in blocked:
                        break
                    cor["reserved"] += 1
                    p = int(nxt[j // 2, p])
                    if p == i:
                        p = int(nxt[j // 2, p])
                    plane, r = pair(mark, figures[p], j % 2 == 1, j >= 2)
                else:
                    raise ValueError("No eligible partner")
                assert i != p
                b.write(plane)
                positions[j, i] = p
                ratios[j, i] = r
            print("contact", STYLES[j], len(figures), flush=True)
    positions.tofile(folder / "partners.u32")
    ratios.tofile(folder / "aspects.f32")
    return dict(excluded=cor, per_layout=len(links), total=positions.size)


@lru_cache(maxsize=24)
def face(index, size):
    return ImageFont.truetype(str(FONTS[index]), size, index=2, layout_engine=ImageFont.Layout.BASIC)


def typeset(sample, variant, rng):
    fid = int(rng.integers(4))
    sz = int(rng.choice([12, 15, 19, 24, 32, 46]))
    f = face(fid, sz)
    size = int(rng.integers(*[(4, 25), (8, 61), (49, 173), (80, 385)][variant]))
    raw = sample[:size]
    if len(raw.strip()) < 4:
        return
    step = int(sz * rng.uniform(1.06, 1.50)) + 1
    across = int(rng.integers(3, min(32, len(raw)) + 1))
    if variant == 0:
        across = len(raw)
    elif variant >= 2:
        across = int(rng.integers(9, 50))
    pad = int(rng.integers(0, sz + 1))
    if variant == 1:
        count = (len(raw) + across - 1) // across
        width = step * count
        img = Image.new("L", (width + 2 * pad, step * across + 2 * pad), 255)
        ctx = ImageDraw.Draw(img)
        for j, ch in enumerate(raw):
            a, b = divmod(j, across)
            ctx.text(
                (width + pad - step * a - step // 2, pad + step * b + step // 2),
                ch,
                font=f,
                fill=0,
                anchor="mm",
            )
    else:
        lines = [raw[j : j + across] for j in range(0, len(raw), across)]
        width = max(round(f.getlength(row)) for row in lines) + 4 + 2 * pad
        img = Image.new("L", (width, 2 * pad + len(lines) * step), 255)
        ctx = ImageDraw.Draw(img)
        for j, row in enumerate(lines):
            ctx.text((pad + 2, pad + j * step + step // 2), row, font=f, fill=0, anchor="lm")
    return img, dict(
        face=fid, size=sz, visible=len(raw), step=step, across=across, pad=pad, box=img.size
    )


def prints(folder, blocked):
    pages.authenticated(ATLAS)
    codec, _ = pages.lexicon()
    dataset = images.Pages(codec, "fit")
    previous_window = set()
    rows = []
    reject = Counter()
    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    counts = defaultdict(Counter)
    train = set()
    cal = set()
    ratios = []
    with (folder / "pages.u8").open("xb") as fp:
        for k, name in enumerate(pages.GROUPS):
            idx = dataset.rows[k]
            chosen = rng.choice(len(idx), min(len(idx), 256), replace=False)
            runs = dataset.pull(np.asarray([[k, j] for j in chosen], dtype="<u8"))
            corpus = np.memmap(pages.original.STORE / name / "fit.idx", pages.original.INDEX, "r")
            for r, at in zip(runs, chosen, strict=True):
                # Never cross an edge. The sampled fragment belongs to
                # the document containing the window's first byte.
                begin = int(r[0] == images.EDGE)
                breaks = np.flatnonzero(r[begin:] >= images.EDGE)
                end = begin + int(breaks[0]) if len(breaks) else len(r)
                words = "".join(map(chr, r[begin : min(end, begin + 384)]))
                words = " ".join(words.split())
                if len(words) < 12:
                    reject["short"] += 1
                    continue
                sig = sign.h(words.encode())
                if sig in previous_window:
                    reject["repeat"] += 1
                    continue
                previous_window.add(sig)
                doc = int(corpus["position"].searchsorted(int(idx[at]) & 0xFFFFFFFF, side="right")) - 1
                assert doc >= 0
                key = f"{name}-{doc}"
                held = int(int(sign.h(key.encode()), 16) % 17 == 0)
                for v in range(4):
                    rendered = typeset(words, v, rng)
                    if not rendered:
                        reject["short_snippet"] += 1
                        continue
                    page, notes = rendered
                    plane, ratio = measure(np.asarray(page))
                    digest = sign.h(plane)
                    if digest in blocked or not plane.any():
                        reject["overlap_or_blank"] += 1
                        continue
                    blocked.add(digest)
                    rows.append(
                        dict(
                            source=name,
                            doc=doc,
                            row=int(at),
                            fragment=sig,
                            cal=held,
                            variant=v,
                            settings=notes,
                            plane=digest,
                        )
                    )
                    (cal if held else train).add(key)
                    counts[name]["cal" if held else "fit"] += 1
                    fp.write(plane)
                    ratios.append(ratio)
            print("pages", name, dict(counts[name]), flush=True)
    assert set(counts) == set(pages.GROUPS) and train and cal and not (train & cal)
    np.asarray(ratios, "<f4").tofile(folder / "page_aspects.f32")
    write(folder / "page_ids.json", rows)
    return dict(
        planes=len(rows),
        counts=dict(counts),
        rejected=reject,
        fit_records=len(train),
        cal_records=len(cal),
    )


def check(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Missing layout measurements")
    s = read(OUT)
    assert s["binding"] == bind(RULE) and s["seed"] == SEED
    assert s["files"] == {f: sha(MATERIAL / f) for f in FILES}
    return s


def main(pin):
    t = perf_counter()
    cg = cpu()
    binding = bind(pin)
    assert not OUT.exists() and not MATERIAL.exists()
    HOME.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HOME) as work:
        folder = Path(work)
        planes, links = sign.signs(FIRST)
        blocked, challenge = protected(folder, planes)
        # Test images never enter either the training or calibration collections.
        figures = recover(links, planes)
        print("originals", len(figures), flush=True)
        pairs = contacts(folder, links, figures, blocked)
        del figures, planes
        drawings = prints(folder, blocked)
        job = dict(
            binding=binding,
            seed=SEED,
            challenge=challenge,
            pairs=pairs,
            pages=drawings,
            files={f: sha(folder / f) for f in FILES},
            cost=receipt(cg, t),
        )
        assert binding == bind(pin)
        folder.rename(MATERIAL)
        write(OUT, job)
        print(sha(OUT), pairs, drawings["planes"], job["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
