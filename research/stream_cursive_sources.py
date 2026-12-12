"""A character-disjoint split of the unaugmented NCCU calligraphic records."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256, sha1
import io
from pathlib import Path
import re
import time
import resource
import subprocess

import cv2
import numpy as np
from PIL import Image
from radial.stream_atlas import normalize
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows

ROOT = Path(".local/stream-v1/materials/cursive.git")
REV = "91595954ff16a0a9a3e522d7ed7e3f38d22c24c1"
OUTPUT = Path("evidence/stream-v1/handwriting/")
LOCAL = Path(".local/stream-v1/handwriting")
BOOK = LOCAL / "originals.jsonl.gz"
NORMAL = LOCAL / "cells.npy"
MANIFEST = OUTPUT / "cursive.json"
NOTICE = OUTPUT / "NCCU-LICENSE.txt"
FOLDS = ("Training", "Validation", "Test")
LIMITS = dict(Training=512, Validation=48, Test=48)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def partition(char):
    if len(char) != 1:
        raise ValueError("One label per split")
    j = int(sha256(("equisymbol-hands-1/" + char).encode()).hexdigest(), 16) % 10
    return FOLDS[max(0, j - 7)]


def names(section):
    if section not in FOLDS:
        raise ValueError(section)
    tree = git("ls-tree", "-r", "-z", REV + ":Cursive_Chinese_Calligraphy_Dataset/" + section)
    for row in tree.split(b"\0")[:-1]:
        entry, path = row.decode().split("\t")
        label, photo = path.split("/")
        mode, kind, oid = entry.split()
        if not (
            mode == "100644"
            and kind == "blob"
            and photo.endswith(".jpg")
            and re.fullmatch(".[0-9]*", label)
            and len(oid) == 40
        ):
            raise ValueError("Unexpected source format")
        yield label, photo, oid


def photos(which):
    with subprocess.Popen(
        ["git", "-C", str(ROOT), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for oid in which:
            proc.stdin.write(oid.encode() + b"\n")
            proc.stdin.flush()
            meta = proc.stdout.readline().strip()
            ident, k, n = meta.split()
            if ident.decode() != oid or k != b"blob" or not 0 < int(n) < 2**20:
                raise ValueError("Unexpected blob")
            raw = proc.stdout.read(int(n))
            if proc.stdout.read(1) != b"\n" or sha1(b"blob " + n + b"\0" + raw).hexdigest() != oid:
                raise ValueError("Git object mismatch")
            yield raw
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("Reading dataset failed")


def collect():
    rows = []
    masks = []
    shapes = Counter()
    classes = defaultdict(set)
    split = defaultdict(set)
    aug = Counter()
    for section in FOLDS:
        work = []
        for label, photo, oid in names(section):
            if "gen" in photo:
                aug[section] += 1
            else:
                work.append((label, photo, oid))
        for rec, image in zip(work, photos(p[2] for p in work), strict=True):
            label, photo, oid = rec
            with Image.open(io.BytesIO(image)) as im:
                if im.format != "JPEG":
                    raise ValueError("Expected JPEG")
                shapes[str((*im.size, im.mode))] += 1
                x = np.array(im.convert("L"))
            z = normalize(x)
            digest = sha256(z.tobytes()).hexdigest()
            rows.append(
                dict(
                    split=section,
                    label=label[0],
                    variant=label,
                    filename=photo,
                    oid=oid,
                    sha=sha256(image).hexdigest(),
                    mask=digest,
                    blank=not bool(z.any()),
                    index=len(masks),
                )
            )
            masks.append(z)
            classes[digest].add(label[0])
            split[digest].add(section)
        print(section, len(work), flush=True)
    return rows, np.array(masks), shapes, classes, split, aug


def allocate(rows, classes, split):
    seen = set()
    flags = defaultdict(Counter)
    counts = defaultdict(Counter)
    for r in rows:
        k, s, c = r["mask"], r["split"], r["label"]
        if r["blank"]:
            decision = "blank"
        elif len(classes[k]) != 1:
            decision = "conflict"
        elif len(split[k]) != 1:
            decision = "cross_split"
        elif partition(c) != s:
            decision = "other_partition"
        elif k in seen:
            decision = "duplicate"
        else:
            decision = "eligible"
            seen.add(k)
            counts[s][c] += 1
        r["decision"] = decision
        flags[s][decision] += 1
    return {
        s: dict(
            rows=sum(flags[s].values()),
            decisions=flags[s],
            labels=len(counts[s]),
            multi=sum(v >= 2 for v in counts[s].values()),
            at_least_four=sum(v >= 4 for v in counts[s].values()),
        )
        for s in FOLDS
    }


def analyze():
    if git("rev-parse", "HEAD").strip().decode() != REV:
        raise ValueError("Expected pinned NCCU data")
    if MANIFEST.exists() or BOOK.exists() or NORMAL.exists():
        raise FileExistsError("Output already exists")
    start = time.perf_counter()
    cv2.setNumThreads(1)
    NOTICE.parent.mkdir(exist_ok=True, parents=True)
    license = git("show", REV + ":LICENSE")
    if b"MIT License" not in license or b"National Chengchi University" not in license:
        raise ValueError("license")
    if NOTICE.exists() and NOTICE.read_bytes() != license:
        raise ValueError("License changed")
    NOTICE.write_bytes(license)
    rows, z, shapes, classes, split, aug = collect()
    if len(rows) != 42862 or aug != {"Training": 630302}:
        raise ValueError("Publisher tallies differ")
    eligible = allocate(rows, classes, split)
    ledger = save_rows(BOOK, rows)
    np.save(NORMAL, z, allow_pickle=False)
    h = dict(
        version="nccu/1",
        revision=REV,
        license=sha(NOTICE),
        source=sha(__file__),
        normalizer=sha("radial/stream_atlas.py"),
        rows=len(rows),
        augmented_not_read=aug,
        original_bytes=sum(len(a) for a in photos(r["oid"] for r in rows)),
        labels=len({r["label"] for r in rows}),
        variants=len({r["variant"] for r in rows}),
        drawings=len({r["sha"] for r in rows}),
        dimensions=shapes,
        masks=len(classes),
        conflicting=sum(len(v) > 1 for v in classes.values()),
        conflicts_by_split={
            s: sum(s in split[k] and len(v) > 1 for k, v in classes.items()) for s in FOLDS
        },
        shared_masks={
            a + "_" + b: sum(a in v and b in v for v in split.values())
            for i, a in enumerate(FOLDS)
            for b in FOLDS[i + 1 :]
        },
        census=eligible,
        qualified=all(eligible[s]["multi"] >= LIMITS[s] for s in FOLDS),
        ledger=ledger,
        bank=sha(NORMAL),
        cpu=time.process_time(),
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        seconds=time.perf_counter() - start,
    )
    write(MANIFEST, h)
    print("complete", sha(MANIFEST), eligible, flush=True)


def enroll(pin):
    if not pin or sha(MANIFEST) != pin:
        raise ValueError("Source receipt")
    h = read(MANIFEST)
    if (
        not h["qualified"]
        or sha(NORMAL) != h["bank"]
        or h["source"] != sha(__file__)
        or h["normalizer"] != sha("radial/stream_atlas.py")
        or sha(NOTICE) != h["license"]
    ):
        raise ValueError("Source binding")
    x = np.load(NORMAL, allow_pickle=False, mmap_mode="r")
    table = list(load_rows(BOOK, h["ledger"]))
    if len(table) != h["rows"] or x.shape != (len(table), 48, 48) or x.dtype != np.uint8:
        raise ValueError("Mismatch")
    result = {s: [] for s in FOLDS}
    seen = set()
    for j, row in enumerate(table):
        if j != row["index"] or sha256(x[j].tobytes()).hexdigest() != row["mask"]:
            raise ValueError("Mask drift")
        if row["decision"] == "eligible":
            if partition(row["label"]) != row["split"] or row["mask"] in seen or row["blank"]:
                raise ValueError("Leaked mask")
            result[row["split"]].append(row)
            seen.add(row["mask"])
    return result, x


if __name__ == "__main__":
    analyze()
