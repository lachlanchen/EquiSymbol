"""Materialise only the training images and address both evaluation folds."""

from collections import Counter
import os
import sys

import cv2
import numpy as np

from equisymbol.visual_dialogue import ink
from . import amounts
from . import study as s
from .study import c


def inspect(fold, index, raw):
    p = ink.photo(raw)
    return dict(
        split=fold,
        index=index,
        source=c.digest(raw),
        rgb=ink.visual_hash(p),
        size=list(p.size),
    ), p


def prepare():
    roster = []
    closed = set()
    overlap = {}
    for fold in s.FOLDS:
        hashes = []
        for index, raw in enumerate(s.pixels(fold)):
            row, _ = inspect(fold, index, raw)
            roster.append(row)
            hashes.append(row["rgb"])
        assert len(hashes) == 100
        overlap[fold] = dict(
            photographs=len(hashes),
            distinct=len(set(hashes)),
            previous=len(set(hashes) & closed),
        )
        closed.update(hashes)
    seen = set()
    train = []
    details = []
    counts = [Counter() for _ in s.ROLES]
    all_words = bad_shapes = 0
    with s.SHAPES.open("xb") as target:
        pairs = zip(s.pixels("train"), s.annotations("train"), strict=True)
        for index, (raw, ann) in enumerate(pairs):
            row, photograph = inspect("train", index, raw)
            row["included"] = row["rgb"] not in closed
            train.append(row)
            if not row["included"]:
                continue
            seen.add(row["rgb"])
            labels = amounts.label(ann)
            if labels["size"] != row["size"]:
                raise ValueError(
                    ("Annotation frame differs", index, labels["size"], row["size"])
                )
            details.append(dict(index=index, rgb=row["rgb"], **labels))
            words = labels["candidates"]
            all_words += len(words)
            bad_shapes += sum(v["geometry"] is None for v in words)
            for field, counter in zip(labels["values"], counts, strict=True):
                counter[field["status"]] += 1
            grey = np.asarray(photograph.convert("L"))
            scaled = cv2.resize(grey, s.SHAPE[::-1], interpolation=cv2.INTER_LINEAR)
            target.write(scaled.tobytes())
            if index % 100 == 0:
                print("train", index, all_words, flush=True)
        target.flush()
        os.fsync(target.fileno())
    assert len(train) == 800 and len(details) >= 750
    assert s.SHAPES.stat().st_size == len(details) * np.prod(s.SHAPE)
    overlap["train"] = dict(
        photographs=len(train),
        admitted=len(details),
        distinct=len(seen),
        excluded=len(train) - len(details),
    )
    pin = c.rows(s.LABELS, details)
    pub = c.rows(s.ROSTER, train + roster)
    s.ROSTER.chmod(0o644)
    return dict(
        roster=pub,
        training=pin,
        greyscale=c.sha(s.SHAPES),
        shape=s.SHAPE,
        source=s.download.REVISION,
        shards=s.download.FILES,
        overlaps=overlap,
        train_annotated_words=all_words,
        train_damaged_boxes=bad_shapes,
        counts=dict(zip(s.ROLES, counts, strict=True)),
    )


def main(study, proof):
    start, b = s.begin("source")
    if (s.STUDY, s.PROOF) != (study, proof):
        raise ValueError("Wrong registration")
    s.W.mkdir(exist_ok=True, mode=0o700, parents=True)
    if s.LABELS.exists() or s.SHAPES.exists() or s.ROSTER.exists():
        raise FileExistsError("Check existing training store")
    cv2.setNumThreads(1)
    result = prepare()
    print(result["overlaps"], result["counts"], flush=True)
    s.finish("source", start, b | c.pins([s.R / "amounts.py"]), **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
