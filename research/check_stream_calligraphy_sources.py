"""Independently join public Bei and Tie metadata and verify source separation."""

from collections import Counter, defaultdict
import hashlib
import json
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
from radial.glyph_sign import center, outline
from radial.glyph_pixels import ink_field
from radial.stream_atlas import normalize
from research.prepare_stream_calligraphy import PREP, DIR, TARGET, MANIFEST, BOOK, ROOT, image_rows
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write


def verify(pin):
    start = time.perf_counter()
    cv2.setNumThreads(1)
    entry = read(PREP)
    if pin != sha(PREP):
        raise ValueError("Preparation changed")
    historical = {json.loads(line)["shape"] for line in (TARGET / "fit.jsonl").read_bytes().splitlines()}
    seen = [
        r
        for r in load_rows(BOOK, read(MANIFEST)["ledger"])
        if (r["split"], r["decision"]) == ("Training", "eligible")
    ]
    raw = {r["sha"] for r in seen}
    masks = {r["mask"] for r in seen}
    work = DIR / "contact"
    work.mkdir(exist_ok=False)
    files = []
    rows = []
    counts = Counter()
    select = []
    faces = defaultdict(set)
    annotations = {}
    photos = defaultdict(list)
    for name in ["bei", "tie"]:
        annotations[name] = json.loads((ROOT / (name + "_annotations.json")).read_text())
        from research.prepare_stream_calligraphy import access

        with access(name) as z:
            for i in z.infolist():
                a = i.filename
                if not i.flag_bits & 0x800:
                    a = a.encode("cp437").decode("gbk")
                photos[name].append(a)
    for i, (r, img) in enumerate(image_rows(pin)):
        c = r["corpus"]
        a = annotations[c][r["metadata"]]
        assert (r["c"], r["kind"], r["grade"], r["hand"]) == (
            a["char"],
            a["script_type"],
            a["quality"],
            a["calligrapher"],
        )
        folder, basename = photos[c][r["order"]].split("/")
        assert r["hand"] in folder and a["filename"] == basename
        blob = outline(center(ink_field(img))[0])
        assert blob.hex() == r["shape"]
        mark = hashlib.blake2b(blob, digest_size=16).hexdigest()
        assert (mark in historical) == r["flags"]["matched"]
        hash_mask = hashlib.sha256(normalize(np.array(img.convert("L"))).tobytes()).hexdigest()
        assert hash_mask == r["mask"] and (hash_mask in masks) == r["flags"]["nccu_mask"]
        assert (r["sha"] in raw) == r["flags"]["nccu_source"]
        k = (c, r["kind"])
        if counts[k] < 2:
            file = work / f"{i:05}.png"
            img.convert("RGBA").save(file)
            files.append(file)
            select.append(i)
        counts[k] += 1
        faces[mark].add(r["c"])
        rows.append((r, mark))
    assert len(faces) == len(rows) == 7020
    for c, b in annotations.items():
        assert sorted(r["metadata"] for r, _ in rows if r["corpus"] == c) == list(range(len(b)))
    assert hashlib.sha256(json.dumps(select).encode()).hexdigest() == entry["selected"]
    keep = Counter()
    author = defaultdict(set)
    for r, m in rows:
        valid = (
            len(r["c"]) == 1
            and r["c"].isalpha()
            and r["grade"] != "missing"
            and len(faces[m]) == 1
            and m not in historical
            and r["sha"] not in raw
            and r["mask"] not in masks
        )
        assert valid == r["clean"]
        if valid:
            keep[r["corpus"]] += 1
        author[r["corpus"]].add(r["hand"])
    assert all(keep[c] == entry["release"][c]["eligible"] for c in annotations)
    contact = work / "inspection.jpg"
    subprocess.run(
        [
            "montage",
            *map(str, files),
            "-background",
            "gray",
            "-tile",
            "5x",
            "-geometry",
            "123x123+3+3",
            str(contact),
        ],
        check=True,
    )
    with Image.open(contact) as im:
        assert im.width > 400 and im.height > 360
    result = dict(
        edition=pin,
        audit=sha(__file__),
        training_file=sha(TARGET / "fit.jsonl"),
        checked_signs=len(historical),
        checked_masks=len(masks),
        images=len(rows),
        clean=keep,
        distinct=len(faces),
        hands={k: len(v) for k, v in author.items()},
        shared_hands=len(set.intersection(*author.values())),
        samples=entry["selected"],
        contact=sha(contact),
        elapsed=time.perf_counter() - start,
    )
    path = PREP.parent / "verification.json"
    if path.exists():
        raise FileExistsError(path)
    write(path, result)
    print("verified", sha(path), keep)


if __name__ == "__main__":
    verify(*sys.argv[1:])
