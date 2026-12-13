"""Synthetic cuts of continuous training print. No predictions enter the labels."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from random import Random
from collections import Counter, defaultdict
import unicodedata as ud

from PIL import ImageFont
from fontTools.ttLib import TTFont
import cv2
import numpy as np

from radial.stream_capture import boundaries
from radial.stream_reading_pixels import panel, coarse
from radial.stream_crop_observation import EXTRA, tone
from research import prepare_stream_reading_layer as original
from research import stream_flow_material as flow
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read

PUBLIC = original.PUBLIC / "crops"
STORE = original.LOCAL / "crops"
FOLDER = STORE / "print"
LEDGER = PUBLIC / "print.json"
DEV = STORE / "transfer"
TEST = PUBLIC / "transfer.json"
STUDY = "24196e29ab345c6c0e1aabe9277b80759f0226eafb6d4d8594810ce6fdf36ee2"
PAPER = "d5e1ab872a5a65efb28e6ff568340c6ad4189a123f399a6da66f83d236f479e4"
PARENT = "da9bf0b51f2557ea292a766410b8b89a0c1e1efbc8811932072ee6b6a23c3d83"
PROOF = "8015c53a42784dda4b01a3d779d29e4ac001aac9941fe4e07d72e75f99ceba88"
LIMIT = 640
COUNTS = {False: 512, True: 24}
SMALL = 16 * 16
WIDTH = 48 * 48 + SMALL
ALPHABET = original.FILES / "alphabet.txt"
SIZES = (19, 22, 25, 28, 31, 34, 38)
FACES = original.TYPE


def signature():
    if not __debug__ or sha(PUBLIC / "design.md") != STUDY:
        raise ValueError("Need original study design")
    base = original.PUBLIC
    assert sha(base / "choice.json") == PARENT and sha(base / "verification.json") == PROOF
    assert sha(flow.RECEIPT) == PAPER
    assert sha(ALPHABET) == read(original.DOC)["files"]["alphabet.txt"]
    paths = [
        original.HERE,
        "research/stream_crop_material.py",
        "research/stream_flow_material.py",
        "radial/stream_atlas.py",
        "radial/stream_capture.py",
        "radial/stream_crop_observation.py",
        "radial/stream_reading_pixels.py",
        "radial/stream_typebank.py",
    ]
    faces = {tag: sha(file) for tag, file, _ in FACES}
    assert all(
        read(original.DOC)["bindings"]["fonts"][key]["sha256"] == value for key, value in faces.items()
    )
    return dict(
        protocol=STUDY,
        parent=PARENT,
        recount=PROOF,
        roster=PAPER,
        alphabet=sha(ALPHABET),
        ink=faces,
        source={path: sha(path) for path in paths},
    )


def alphabet():
    text = ALPHABET.read_text("utf8")
    assert len(text) == len(set(text)) == 34840 and " " in text
    return {c: i for i, c in enumerate(text)}


def sample():
    f = "prepared.jsonl.gz"
    info = flow.verified(PAPER, only=[f])
    with_counts = defaultdict(list)
    for member in load_rows(flow.SOURCE / f, info["files"][f]):
        k = member["collection"]
        validation = member["validation"]
        selected = with_counts[k, validation]
        if len(selected) < COUNTS[validation]:
            selected.append(member)
    for k in flow.COLLECTIONS:
        for v in COUNTS:
            assert 0 < len(with_counts[k, v]) <= COUNTS[v]
            yield from with_counts[k, v]


def document(corpus, item):
    family, text = corpus.get(item["index"], 1024)
    assert family == item["identity"] and item["address"] == flow.h(text)
    return text[:LIMIT]


def seed(tag):
    return int(flow.h(tag + "/0931/type")[:15], 16)


@lru_cache(None)
def coverage(i):
    _, path, j = FACES[i]
    with TTFont(path, fontNumber=j, lazy=True) as f:
        return {k for k, v in f.getBestCmap().items() if f.getGlyphID(v)}


@lru_cache(None)
def font(i, pt):
    _, file, j = FACES[i]
    return ImageFont.truetype(str(file), pt, index=j, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(100000)
def stencil(i, pt, c):
    if ord(c) not in coverage(i) or not c.isprintable() or ud.category(c).startswith("M"):
        return None
    face = font(i, pt)
    dx = int(round(face.getlength(c)))
    if dx <= 0:
        return None
    if c == " ":
        return (dx, 0, 0, None)
    mask, (a, b) = face.getmask2(c, mode="L", anchor="ls")
    if not mask.getbbox():
        return None
    x = np.frombuffer(bytes(mask), np.uint8).reshape(mask.size[::-1])
    return (dx, a, b, x)


def choose(rng, text):
    cjk = any(ord(c) > 0x2E7F and not c.isspace() for c in text)
    return (
        rng.choices([0, 1, 2, 3, 8], [11, 9, 2, 1, 2])[0]
        if cjk
        else rng.choices([0, 1, 2, 4, 5, 6, 7, 8], [10, 7, 1, 3, 2, 3, 4, 1])[0]
    )


def strokes(text, i, pt, letters, counts):
    run = []
    for j, c in enumerate(text):
        if c == "\n":
            counts["newline"] += 1
            continue
        if c not in letters:
            counts["no_label"] += 1
            continue
        hit = None
        for choice in dict.fromkeys((i, 0, 8, 9, 3, 2, 7)):
            hit = stencil(choice, pt, c)
            if hit is not None:
                counts["substitute_face"] += int(choice != i)
                break
        if hit is None:
            counts["no_shape"] += 1
            continue
        run.append((letters[c], hit, j))
    return run


def exposure(r, noise, ink):
    """Render one line. Modifications precede the cuts."""
    if r.random() < 0.2:
        return 255 - ink
    light = r.uniform(158.0, 255.0)
    dark = r.uniform(0.0, light * 0.46)
    slope = r.uniform(-36, 36)
    field = light + np.linspace(-slope, slope, ink.shape[1], dtype=np.float32)
    x = field[None, :] - ink * (field[None, :] - dark) / 255
    sigma = r.uniform(0.07, 1.14)
    x = cv2.GaussianBlur(x.astype(np.float32), (5, 5), sigma)
    x += noise.standard_normal(x.shape, dtype=np.float32) * r.uniform(0, 8)
    a = x.round().clip(0, 255).astype("u1")
    if r.random() < 0.82:
        _, b = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, r.randrange(45, 97)])
        a = cv2.imdecode(b, cv2.IMREAD_GRAYSCALE)
    if r.random() < 0.045:
        a = 255 - a
    return a


def render(run, pt, rng, noise):
    """Place neighbours in one raster before jittering the estimated centres."""
    pad = pt * 2
    w = sum(x[1][0] for x in run)
    ink = np.zeros((4 * pt, w + 2 * pad), np.uint8)
    offset = pad
    for _, (dx, a, b, mask), _ in run:
        if mask is not None:
            j = max(0, offset + a)
            k = max(0, pad + b)
            n, m = mask.shape
            # Clip unusually wide overhangs at the outside of the scratch raster.
            area = ink[k : k + n, j : j + m]
            np.maximum(area, mask[: area.shape[0], : area.shape[1]], out=area)
        offset += dx
    left, top, width, height = cv2.boundingRect(ink)
    if not width:
        top, height = pt, pt
    top = max(0, min(top, pad - pt // 2))
    bottom = min(4 * pt, max(top + height, pad + 1) + rng.randint(0, pt // 6 + 2))
    top = max(0, top - rng.randint(0, pt // 6 + 2))
    margin = rng.randint(0, pt // 5 + 1)
    start = pad - margin
    picture = exposure(rng, noise, ink[top:bottom, start : pad + w + margin])
    jitter = rng.uniform(0.015, 0.26)
    x = margin
    centres = []
    for _, (dx, a, b, mask), _ in run:
        centres.append(x + dx * (0.5 + rng.uniform(-jitter, jitter)))
        x += dx
    if np.median(picture[0]) > 127:
        shade = (255 - picture) / 255.0
    else:
        shade = picture / 255.0
    profile = (shade**1.6).sum(0)
    ends = boundaries(picture.shape[1], centres, profile)
    return picture, ends


def pack(parts):
    """One 48 square tight view, one 16 square reference, twelve side measurements."""
    fields = np.empty((len(parts), 2, 48, 48), np.uint8)
    radiometry = np.empty((len(parts), EXTRA), dtype="<f2")
    for i, q in enumerate(parts):
        fields[i] = panel(q)
        radiometry[i] = tone(q)
    images = np.concatenate(
        (fields[:, 1].reshape(len(parts), 48**2), coarse(fields[:, 0]).reshape(len(parts), SMALL)), 1
    )
    return images, radiometry


def generate(text, family, labels):
    s = seed(family)
    rng = Random(s)
    noise = np.random.default_rng(s ^ 0x7C44)
    counts = Counter(requested=len(text))
    cursor = 0
    prepared = []
    compressed = []
    optical = []
    words = []
    pixels = sha256()
    while cursor < len(text):
        length = rng.randrange(24, 58)
        q = text[cursor : cursor + length]
        i = choose(rng, q)
        pt = rng.choice(SIZES)
        line = strokes(q, i, pt, labels, counts)
        if len(line) < 2:
            counts["short"] += len(line)
            cursor += len(q)
            continue
        picture, edges = render(line, pt, rng, noise)
        pixels.update(np.array(picture.shape, dtype="<i4").tobytes())
        pixels.update(picture.tobytes())
        pixels.update(np.asarray(edges, dtype="<i4").tobytes())
        parts = [picture[:, j:k] for j, k in zip(edges[:-1], edges[1:], strict=True)]
        x, levels = pack(parts)
        compressed.append(x)
        optical.append(levels)
        words.extend(t[0] for t in line)
        prepared.append([cursor, len(q), i, pt, len(line)])
        counts.update(printed=len(line), rows=1, spaces=sum(t[0] == labels[" "] for t in line))
        cursor += len(q)
    assert counts["requested"] == sum(
        counts[k] for k in ("printed", "short", "no_shape", "no_label", "newline")
    )
    return (
        np.concatenate(compressed) if compressed else np.empty((0, WIDTH), "u1"),
        np.concatenate(optical) if optical else np.empty((0, EXTRA), "<f2"),
        np.array(words, dtype="<u2"),
        dict(lines=prepared, counts=dict(counts), original=pixels.hexdigest()),
    )


def confirmed(checkpoint, *, skip_images=False):
    if not checkpoint or sha(LEDGER) != checkpoint:
        raise ValueError("Need the external crop receipt")
    r = read(LEDGER)
    assert r["bindings"] == signature()
    assert set(r["files"]) == {"matrix.u8", "contrast.f16", "targets.u16", "addresses.jsonl.gz"}
    for name, digest in r["files"].items():
        if not skip_images or name != "matrix.u8":
            assert sha(FOLDER / name) == digest
    return r
