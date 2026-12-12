"""Separate visual evidence, optimization examples and disjoint query faces."""

from __future__ import annotations
import hashlib
from io import BytesIO
from pathlib import Path
import time
from zipfile import ZipFile

import cv2
import numpy as np
import regex
from PIL import ImageFont
from fontTools.ttLib import TTFont

from research.stream_legend import sha, read, write, ASSETS, ROOT, EVIDENCE, FONTROOT
import research.stream_historical_faces as faces

PRIVATE = ROOT / "ancient/reading"
PUBLIC = EVIDENCE / "ancient/reading"
PLAN = "6c938ff784d35120ba85b12f52b09613483f0a5c9abb74f2cb333c8e1aa6f287"
BANK = PRIVATE / "support.npz"
OPT = PRIVATE / "train.npz"
QUERY = PRIVATE / "novel.npz"
LABELS = PRIVATE / "names.txt"
ALPHABET = ASSETS / "alphabet.json"
PROOF = PUBLIC / "sources.json"
SEED = 20270105
NOVEL = 1360
SOURCES = (
    ("opentype/noto/NotoSerifCJK-Regular.ttc", 3),
    ("opentype/noto/NotoSerifCJK-Medium.ttc", 2),
    ("opentype/noto/NotoSerifCJK-Bold.ttc", 3),
    ("opentype/noto/NotoSansCJK-Regular.ttc", 3),
    ("truetype/arphic/ukai.ttc", 2),
    ("truetype/arphic/uming.ttc", 2),
    ("truetype/hanazono/HanaMinA.ttf", 0),
)
TEST = (("truetype/arphic-bkai00mp/bkai00mp.ttf", 0), ("opentype/noto/NotoSerifCJK-Black.ttc", 3))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def inventory():
    if sha(PUBLIC / "plan.md") != PLAN:
        raise ValueError("registration mismatch")
    chars = regex.findall(r"\p{Unified_Ideograph}", read(ALPHABET)["alphabet"])
    if len(chars) != 21760 or len(set(chars)) != 21760:
        raise ValueError("changed character inventory")
    return "".join(sorted(chars, key=lambda c: digest(("reference/new/1/" + c).encode())))


def historical():
    for n in faces.PAIRS:
        blob = (faces.ROOT / Path(n).name).read_bytes()
        faces.verify(n, blob)
        if n.endswith(".zip"):
            with ZipFile(BytesIO(blob)) as f:
                (real,) = [t for t in f.namelist() if t.endswith("-Real.ttf")]
                yield (
                    real,
                    0,
                    f.read(real),
                    dict(license=digest(f.read("OFL.txt")), kind="manuscript", container=digest(blob)),
                )
        if n.endswith(".ttf"):
            license = (faces.ROOT / "OFL.txt").read_bytes()
            faces.verify("OFL.txt", license)
            yield n, 0, blob, dict(kind="regular", license=digest(license))


def local(sources):
    for name, index in sources:
        yield name, index, (FONTROOT / name).read_bytes(), dict(kind="regular")


def paint(ink):
    canvas = np.zeros((48, 48), np.uint8)
    x, y, w, h = cv2.boundingRect(ink)
    if not w or not h:
        return None
    s = 40 / max(w, h)
    a, b = max(1, round(w * s)), max(1, round(h * s))
    j, k = (48 - a) // 2, (48 - b) // 2
    canvas[k : k + b, j : j + a] = cv2.resize(
        ink[y : y + h, x : x + w], (a, b), interpolation=cv2.INTER_AREA if s <= 1 else cv2.INTER_LINEAR
    )
    return canvas


def collect(sets, letters, seen, novel=False):
    labels = []
    pixels = []
    font_ids = []
    report = []
    for i, (name, idx, blob, extra) in enumerate(sets):
        with TTFont(BytesIO(blob), fontNumber=idx, lazy=True) as ttf:
            cmap = {code for code, gn in ttf.getBestCmap().items() if ttf.getGlyphID(gn) > 0}
        face = ImageFont.truetype(BytesIO(blob), 64, index=idx, layout_engine=ImageFont.Layout.BASIC)
        stats = dict(
            face=name,
            collection_index=idx,
            file=digest(blob),
            family=face.getname(),
            mapped=0,
            empty=0,
            duplicate_support=0,
            duplicate_query=0,
            retained=0,
            **extra,
        )
        for j, c in enumerate(letters):
            if ord(c) not in cmap:
                continue
            stats["mapped"] += 1
            mask = face.getmask(c, "L")
            cell = paint(np.frombuffer(bytes(mask), dtype=np.uint8).reshape(mask.size[::-1]))
            if cell is None:
                stats["empty"] += 1
                continue
            key = digest(cell)
            # Every occurrence remains available at inference. No held mask,
            # even under an unrelated character or face, can enter training.
            if novel and key in seen:
                stats["duplicate_support" if seen[key][0] != "query" else "duplicate_query"] += 1
                continue
            if novel:
                seen[key] = ("query", j)
            elif key not in seen:
                seen[key] = ("support", j)
            elif seen[key][1] != j:
                seen[key] = ("ambiguous", -1)
            else:
                stats["duplicate_support"] += 1
            labels.append(j)
            pixels.append(cell)
            font_ids.append(i)
            stats["retained"] += 1
        report.append(stats)
        print(name, stats["mapped"], stats["retained"], stats["duplicate_support"], flush=True)
    return np.stack(pixels), np.array(labels, dtype=np.int32), np.array(font_ids, dtype=np.uint8), report


def fit_index(x, y, f, seen):
    ok = (y >= NOVEL) & np.array([seen[digest(c)][0] != "ambiguous" for c in x])
    ids = np.flatnonzero(ok)
    distinct, classes = np.unique(y[ids], return_inverse=True)
    # Compact target addresses independent of the inference bank's indexes.
    return ids, classes.astype("i4"), distinct


def main():
    from research.emit_stream_inline import cpu, receipt
    from itertools import chain

    cg = cpu()
    started = time.perf_counter()
    if PROOF.exists():
        raise FileExistsError(PROOF)
    letters = inventory()
    PRIVATE.mkdir(exist_ok=True, parents=True)
    seen = {}
    x, y, f, meta = collect(chain(local(SOURCES), historical()), letters, seen)
    u, n = np.unique(y, return_counts=True)
    if len(u) != len(letters):
        raise ValueError(f"missing {len(letters)-len(u)} entries")
    ids, cls, known = fit_index(x, y, f, seen)
    novel, labels, s, held = collect(local(TEST), letters[:NOVEL], seen, True)
    if min(known) < NOVEL or max(labels) >= NOVEL:
        raise AssertionError("cross-partition label")
    if {digest(p) for p, t in zip(x, y) if t < NOVEL}.intersection(digest(x[i]) for i in ids):
        raise AssertionError("training pixel conflict")
    manuscript = np.array([m["kind"] == "manuscript" for m in meta])[f[ids]]
    np.savez(BANK, images=x, addresses=y, faces=f)
    np.savez(OPT, images=x[ids], categories=cls, manuscript=manuscript)
    np.savez(QUERY, images=novel, addresses=labels, faces=s)
    LABELS.write_text(letters, encoding="utf8")
    out = dict(
        protocol=PLAN,
        alphabet=sha(ALPHABET),
        reference_faces=meta,
        query_faces=held,
        examples=len(x),
        identities=len(u),
        distinct_pixels=sum(t != "query" for t, _ in seen.values()),
        min_views=int(n.min()),
        max_views=int(n.max()),
        held=NOVEL,
        training_images=len(ids),
        training_manuscript=int(manuscript.sum()),
        training_classes=len(known),
        nonheld_excluded=int((y >= NOVEL).sum() - len(ids)),
        ambiguous_pixels=sum(t == "ambiguous" for t, _ in seen.values()),
        uncrossed_bitmaps=True,
        queries=len(labels),
        queried_identities=len(set(labels)),
        files={p.name: sha(p) for p in (BANK, OPT, QUERY, LABELS)},
        implementation=sha(__file__),
        acquisition=sha(faces.__file__),
        cost=receipt(cg, started),
    )
    write(PROOF, out)
    print(out["examples"], out["training_classes"], out["queried_identities"], sha(PROOF))


def check(pin, *paths):
    if sha(PROOF) != pin:
        raise ValueError("external material digest mismatch")
    card = read(PROOF)
    if card["protocol"] != sha(PUBLIC / "plan.md") or card["implementation"] != sha(__file__):
        raise ValueError("changed source or sampling plan")
    if any(card["files"][p.name] != sha(p) for p in paths):
        raise ValueError("corrupt image bank")
    return card


if __name__ == "__main__":
    main()
