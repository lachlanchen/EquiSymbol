"""Seal the HUST-OBC cross-collection experiment before model fitting."""

from collections import Counter, defaultdict
import os
import time
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
import orjson
from radial.glyph_sign import H, outline
from research.stream_legend import sha, read, write
from research.stream_oracle_data import (
    LOCAL,
    PREVIOUS,
    PUBLIC,
    SOURCES,
    INVENTORY,
    PINS,
    OVERLAP,
    NAMES,
    Screen,
    check,
    digest,
    members,
    validate,
    shape,
)

EMPTY = bytes(128)


def prior():
    meta = read(INVENTORY)
    photos = read(PUBLIC.parent / "printed.json")
    pins = {
        PREVIOUS / k: v
        for k, v in meta["files"].items()
        if k.endswith((".code", "-type.json")) or k in ("fit.jsonl", "alphabet.json")
    }
    pins[PREVIOUS / "printed.npz"] = photos["output"]
    check(pins)
    with (PREVIOUS / "fit.jsonl").open("rb") as f:
        names = Counter(orjson.loads(row)["c"] for row in f)
    if len(names) != 12480:
        raise ValueError("changed heritage identities")
    records = []
    for k in ("fit", "dev", "test"):
        b = (PREVIOUS / (k + ".code")).read_bytes()
        if len(b) != 128 * meta["counts"][k]["images"]:
            raise ValueError("bad shape inventory")
        records.extend(b[j : j + 128] for j in range(0, len(b), 128))
    if len(records) != len(set(records)):
        raise ValueError("expected distinct heritage shapes")
    sizes = dict(heritage=len(records))
    with np.load(PREVIOUS / "printed.npz") as book:
        for ink in book["ink"]:
            records.append(outline(ink))
    sizes["training_prints"] = len(records) - sizes["heritage"]
    for k in ("dev", "test"):
        registry = read(PREVIOUS / (k + "-type.json"))
        for r in registry:
            raw = (PREVIOUS / (k + "-type") / (r["png"] + ".png")).read_bytes()
            if digest(raw) != r["png"]:
                raise ValueError("damaged print control")
            records.append(shape(raw)[1])
        sizes[k + "_print_controls"] = len(registry)
    unique = list(dict.fromkeys(r for r in records if r != EMPTY))
    sizes["unique"] = len(unique)
    return names, unique, sizes, pins


def label_map(z, q, groups):
    a = orjson.loads(z.read(q["HUST-OBC/deciphered/ID_to_chinese.json"]))
    b = orjson.loads(z.read(q["HUST-OBC/deciphered/chinese_to_ID.json"]))
    if set(a) != {k for seq in groups.values() for k in seq} or any(b[v] != k for k, v in a.items()):
        raise ValueError("ID mapping is inconsistent")
    literal = {}
    for i, ids in groups.items():
        values = {a[k] for k in ids}
        c = a[ids[0]]
        literal[i] = c if len(values) == 1 and len(c) == 1 else None
    return literal


def collisions(views, labels):
    first = {}
    conflict = set()
    for i, (v, lab) in enumerate(zip(views, labels, strict=True)):
        start = first.setdefault(v, i)
        if lab != labels[start]:
            conflict.add(v)
    return [
        (
            "empty"
            if v == EMPTY
            else "conflict"
            if v in conflict
            else "repeat"
            if first[v] != i
            else "first"
        )
        for i, v in enumerate(views)
    ]


def exclusions(screen, views, banks):
    n = len(views)
    result = [{} for _ in range(n)]
    for key, bank in banks.items():
        exact = dict.fromkeys(bank)
        remaining = []
        for j, v in enumerate(views):
            if v != EMPTY and v in exact:
                result[j][key] = "identical"
            elif v != EMPTY:
                remaining.append(j)
        witness = screen([views[j] for j in remaining], bank)
        for j, idx in zip(remaining, witness.tolist(), strict=True):
            if idx >= 0:
                result[j][key] = "near"
    return result


def examples(z, q, book, part, source, rows, seen, limit):
    k = 0
    for name, c in book:
        if c is None and not any(
            name.lower().endswith("." + ext) for ext in ("png", "jpg", "jpeg", "bmp", "tiff", "tif")
        ):
            continue
        src = name.split("/")[-1][0]
        raw = z.read(q[name])
        img, code, dark, gray = shape(raw)
        if c is None:
            if code == EMPTY or code in seen:
                continue
            seen.add(code)
        if src not in "HGXYL":
            raise ValueError("unlisted provenance")
        if len(source[src]) < 2 and code != EMPTY:
            source[src].append((gray, 255 - img))
        row = dict(
            index=k,
            path=name,
            source=src,
            category=c,
            sha256=digest(raw),
            normalized=digest(img),
            outline=digest(code),
            dark_field=dark,
            width=gray.shape[1],
            height=gray.shape[0],
        )
        rows.append(row)
        yield img, code
        k += 1
        if k == limit:
            break


def sheet(source):
    # Audit only. Keep original and renderer output side by side.
    plates = []
    for key, values in sorted(source.items()):
        buf = []
        for gray, norm in values:
            h, w = gray.shape
            t = 112 / max(h, w)
            h, w = round(h * t), round(w * t)
            one = np.full((120, 120), 235, np.uint8)
            i, j = (120 - h) // 2, (120 - w) // 2
            one[i : i + h, j : j + w] = cv2.resize(
                gray, (w, h), interpolation=cv2.INTER_AREA if t < 1 else cv2.INTER_NEAREST
            )
            companion = cv2.resize(norm, (120, 120), interpolation=cv2.INTER_NEAREST)
            buf.extend([one, companion, np.full((120, 6), 110, np.uint8)])
        if len(buf) != 6:
            raise ValueError(f"too few source checks {key}")
        plates.append(np.hstack(buf))
    return np.vstack(plates)


def summary(rows):
    strict = [r for r in rows if r["eligible"]]

    def counts(seq):
        return dict(
            rows=len(seq), categories=len({r["category"] for r in seq if r["category"] is not None})
        )

    def details(seq):
        return {
            **counts(seq),
            "literal": counts([r for r in seq if r["literal"] is not None]),
            "known": counts([r for r in seq if r["training"] > 0]),
            "enrolled": counts([r for r in seq if r["enrolled"]]),
            "source": Counter(r["source"] for r in seq),
        }

    return dict(
        total=len(rows),
        full=details(rows),
        clean=details(strict),
        dark=sum(r["dark_field"] for r in rows),
        distinct_sources=len({r["sha256"] for r in rows}),
        within=Counter(r["within"] for r in rows),
        cross=Counter(k + "_" + v for r in rows for k, v in r["cross"].items()),
    )


def run():
    cv2.setNumThreads(1)
    start = time.perf_counter()
    if SOURCES.exists():
        raise FileExistsError(SOURCES)
    os.umask(0o077)
    check(PINS)
    names, old, sizes, extra = prior()
    screen = Screen()
    print("verified prior", sizes, flush=True)
    with ZipFile(LOCAL / "HUST-OBC.zip") as z:
        q = members(z)
        groups, books = validate(q)
        literals = label_map(z, q, groups)
        licensed = set(old)
        banks = {"prior": old}
        counts = {}
        files = {}
        anchors = Counter()
        bytes_seen = set()
        for split in NAMES:
            if split == "unassigned":
                keys = [n for n in q if n.startswith("HUST-OBC/undeciphered/")]
                book = [(p, None) for p in sorted(keys, key=lambda n: digest(n.encode("utf8")))]
                lim = 1024
            else:
                book = books[split]
                lim = len(book)
            source = defaultdict(list)
            rows = []
            codes = []
            u = LOCAL / (split + ".u8")
            with u.open("wb") as f:
                for img, code in examples(z, q, book, split, source, rows, licensed, lim):
                    if img.shape != (H, H):
                        raise ValueError("unexpected size")
                    f.write(img)
                    codes.append(code)
            if len(codes) != lim:
                raise ValueError("short panel")
            dup = collisions(codes, [r["category"] for r in rows])
            crossed = exclusions(screen, codes, banks) if split != "unassigned" else [{} for _ in codes]
            if split in ("train", "val"):
                banks[split] = list(dict.fromkeys(c for c in codes if c != EMPTY))
            licensed.update(codes)
            for i, r in enumerate(rows):
                label = r["category"]
                c = literals.get(label)
                eligible = dup[i] == "first" and not crossed[i]
                if split == "train" and eligible:
                    anchors[label] += 1
                r.update(
                    literal=c,
                    training=names[c],
                    within=dup[i],
                    cross=crossed[i],
                    earlier_bytes=r["sha256"] in bytes_seen,
                    eligible=eligible,
                    enrolled=bool(anchors[label]),
                    anchor_rank=anchors[label] if split == "train" and eligible else None,
                )
            if split == "train":
                for r in rows:
                    r["enrolled"] = bool(anchors[r["category"]])
            counts[split] = {
                **summary(rows),
                "earlier_bytes": sum(r["earlier_bytes"] for r in rows),
                "review_rows": sorted(source),
            }
            bytes_seen.update(r["sha256"] for r in rows)
            info = LOCAL / (split + ".jsonl")
            with info.open("wb") as f:
                for r in rows:
                    f.write(orjson.dumps(r, option=orjson.OPT_APPEND_NEWLINE))
            photo = LOCAL / (split + "-checks.png")
            if not cv2.imwrite(str(photo), sheet(source)):
                raise IOError(photo)
            files.update({p.name: sha(p) for p in (u, info, photo)})
            print(
                split,
                len(rows),
                counts[split]["clean"],
                "after",
                time.perf_counter() - start,
                flush=True,
            )
    more = {
        "code": {
            str(p): sha(p)
            for p in [
                Path("research/prepare_stream_oracle.py"),
                Path("research/stream_oracle_data.py"),
                Path("radial/glyph_sign.py"),
                Path("research/stream_legend.py"),
                OVERLAP,
            ]
        },
        "inputs": {str(k): v for k, v in {**PINS, **extra}.items()},
        "files": files,
        "prior": sizes,
        "counts": counts,
        "release": "19753c1f4378f10bbeb8e4d4030c4a1c23846edb",
        "publisher_categories": len(groups),
        "one_name": sum(c is not None for c in literals.values()),
        "training_categories_by_examples": Counter(min(n, 5) for n in anchors.values()),
        "seconds": time.perf_counter() - start,
    }
    write(SOURCES, more)
    SOURCES.chmod(0o644)
    print(sha(SOURCES), flush=True)


if __name__ == "__main__":
    run()
