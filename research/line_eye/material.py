"""Supervise centers with typesetting advances, restricted to the authenticated training books."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np
from PIL import Image

from radial.ilm.line_geometry import HEIGHT, bands, normalize_line
from radial.ilm.tokens import TILES
from research.line_eye import sources as data
from research import stream_crop_material as crop
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

STORE = data.LOCAL / "press"
MATERIAL = data.PUBLIC / "press.json"
PLATE = Path("models/glyph-stream/tiles/manifest.json")
WIDTH = 416
CAP = 48
SEED = 8125241
FONT_IDS = (0, 1, 4, 6, 7)
FALLBACK = (0, 1, 7, 8, 9)
SIZES = (19, 23, 26, 31, 36)
FILES = ("lines.u8", "labels.u16", "centers.f32")
KEYS = 28533


def support():
    if sha(PLATE) != TILES:
        raise ValueError("Incorrect palette")
    alphabet = read(PLATE)["alphabet"]
    assert len(set(alphabet)) == len(alphabet) == KEYS and " " not in alphabet
    return " " + alphabet


def settings():
    assert data.bindings()["plan"] == data.DESIGN
    return dict(
        source=crop.PAPER,
        plan=data.DESIGN,
        render=sha(__file__),
        palette=TILES,
        geometry=sha("radial/ilm/line_geometry.py"),
        input=sha("research/line_eye/sources.py"),
        old=sha("research/stream_crop_material.py"),
        draw=sha("research/prepare_stream_reading_layer.py"),
        flow=sha("research/stream_flow_material.py"),
        questions=data.PAGES,
        faces={n: sha(p) for i, (n, p, j) in enumerate(crop.FACES) if i in set(FONT_IDS + FALLBACK)},
        sizes=SIZES,
        seed=SEED,
        width=WIDTH,
        max_slots=CAP,
    )


def canonical(text):
    return "".join(text.casefold().split())


def forbidden():
    text = [s for _, s in data.text_inputs()]
    text.extend(x["question"] for x in data.old.panel.inputs(data.old.PANEL))
    assert len(text) == 2048
    return {canonical(t) for t in text}


def stamp_line(line, pt):
    """Place the actual masks in a common coordinate system. No pre-segmented crops."""
    left = pt * 2
    dx = sum(v[1][0] for v in line)
    ink = np.zeros((pt * 4, left * 2 + dx), np.uint8)
    points = []
    for label, (width, x, y, mask) in line:
        if mask is not None:
            a, b = left + x, pt * 2 + y
            h, w = mask.shape
            if min(a, b) < 0 or a + w > ink.shape[1] or b + h > ink.shape[0]:
                return None, "oversize"
            dest = ink[b : b + h, a : a + w]
            np.maximum(dest, mask, out=dest)
        points.append((label, left + width / 2, width))
        left += width
    im = Image.fromarray(ink)
    detected = bands(im)
    if len(detected) != 1:
        return None, "ambiguous"
    region = normalize_line(im, *detected[0], width=WIDTH)
    labels = np.zeros(CAP, np.uint16)
    x = np.zeros((CAP, 2), np.float32)
    # Slot zero denotes padding, one a visible gap and the rest one-based alphabet addresses.
    for i, (label, ctr, width) in enumerate(points):
        labels[i] = label + 1
        x[i] = region.place(ctr), region.scale * width
    centers = x[: len(points), 0]
    if centers.min() < 0 or centers.max() >= WIDTH or (np.diff(centers // 2) < 1).any():
        return None, "crowded"
    return (region.picture.tobytes(), labels.tobytes(), x.tobytes()), "ok"


def cuts(text, doc, lookup, count, mix):
    rng = Random(crop.seed(doc) + SEED)
    cjk = any(ord(c) > 0x2E80 for c in text)

    def one():
        if cjk:
            return rng.choice(FONT_IDS[:2])
        return rng.choices(FONT_IDS, [7, 6, 2, 1, 2])[0]

    i = one()
    pt = rng.choice(SIZES)
    line = []
    extent = 0

    def flush():
        while line and not line[-1][0]:
            line.pop()
        if len(line) >= 4:
            values, reason = stamp_line(line, pt)
            count[reason] += 1
            if values is not None:
                count["positions"] += len(line)
                count["spaces"] += sum(not label for label, _ in line)
                mix[crop.FACES[i][0]] += 1
                return values
        elif line:
            count["short"] += 1
        return None

    for c in text:
        if c == "\n":
            record = flush()
            if record is not None:
                yield record
            extent = 0
            line = []
            i = one()
            pt = rng.choice(SIZES)
            continue
        if c not in lookup:
            count["outside"] += 1
            continue
        if c == " " and not line:
            continue
        hit = None
        for role in dict.fromkeys((i, *FALLBACK)):
            hit = crop.stencil(role, pt, c)
            if hit is not None:
                count["fallback"] += int(role != i)
                break
        if hit is None:
            count["missing"] += 1
            continue
        line.append((lookup[c], hit))
        extent += hit[0]
        if extent >= pt * 11.5 or len(line) >= CAP:
            record = flush()
            if record is not None:
                yield record
            line = []
            extent = 0
            i = one()
            pt = rng.choice(SIZES)
    if line:
        record = flush()
        if record is not None:
            yield record


def produce(path):
    lookup = {c: k for k, c in enumerate(support())}
    stats = {k: Counter() for k in crop.flow.COLLECTIONS}
    mix = Counter()
    prior = None
    archived = []
    seen, bodies = set(), set()
    forbidden_q = forbidden()
    # A prefix index avoids scanning each character against the full question roster.
    prefixes = {}
    for q in forbidden_q:
        assert len(q) >= 12
        prefixes.setdefault(q[:12], []).append(q)
    with ExitStack() as stack:
        streams = [stack.enter_context((path / f).open("xb")) for f in FILES]
        n = 0
        for item in crop.sample():
            assert item["identity"] not in seen
            seen.add(item["identity"])
            name = item["collection"]
            out = stats[name]
            if item["validation"]:
                out["excluded_validation"] += 1
                continue
            if prior != name:
                print("source", n, name, flush=True)
                corpus = crop.flow.Corpus(name, "fit")
                prior = name
            text = crop.document(corpus, item)
            address = canonical(text)
            if address in bodies:
                out["duplicate"] += 1
                continue
            if any(
                address.startswith(q, j)
                for j in range(len(address) - 11)
                for q in prefixes.get(address[j : j + 12], ())
            ):
                out["collision"] += 1
                continue
            bodies.add(address)
            base = n
            for block in cuts(text, item["identity"], lookup, out, mix):
                assert (
                    len(block[0]) == HEIGHT * WIDTH
                    and len(block[1]) == 2 * CAP
                    and len(block[2]) == 8 * CAP
                )
                for stream, value in zip(streams, block, strict=True):
                    stream.write(value)
                n += 1
            if n > base:
                out["documents"] += 1
                archived.append(
                    dict(
                        group=name,
                        identity=item["identity"],
                        address=item["address"],
                        first=base,
                        lines=n - base,
                    )
                )
    assert (
        sum(q["ok"] for q in stats.values()) == n and n > 1000 and all(q["ok"] for q in stats.values())
    )
    return dict(
        rows=n, sources=stats, faces=mix, documents=archived, files={f: sha(path / f) for f in FILES}
    )


def verify(pin):
    if not __debug__ or not pin or sha(MATERIAL) != pin:
        raise ValueError("Authenticate the training press")
    meta = read(MATERIAL)
    bound = settings()
    bound["sizes"] = list(bound["sizes"])
    if meta["bindings"] != bound or any(sha(STORE / k) != v for k, v in meta["files"].items()):
        raise ValueError("Training material changed")
    return meta


def main(plan):
    t = perf_counter()
    cg = cpu()
    assert not STORE.exists() and not MATERIAL.exists() and plan == data.DESIGN
    data.LOCAL.mkdir(parents=True, exist_ok=True)
    binding = settings()
    with TemporaryDirectory(dir=data.LOCAL) as tmp:
        path = Path(tmp)
        result = produce(path)
        assert binding == settings()
        cost = receipt(cg, t)
        assert cost["seconds"] < 2700 and not cost["swap_bytes"]
        path.rename(STORE)
    write(MATERIAL, dict(**result, bindings=binding, cost=cost))
    print(sha(MATERIAL), result["rows"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
