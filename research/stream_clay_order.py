"""Prepare adjacent sign counts, excluding every photographed evaluation or fitting tablet."""

from collections import Counter, defaultdict
from pathlib import Path
import time
import subprocess
import numpy as np

from research.stream_tablets import (
    DATA,
    NAME,
    REVISION,
    ROOT,
    PUBLIC,
    SOURCES,
    names,
    read_csv,
)
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

PIN = "d7f622a8bdd8d1e6ad6167d200aec53292adcb1f90292f4ff64a09050fa83282"
PLAN = "e36c39ab269de0616325b03e5b1c95824fc4f3ebc53b6dac9e3e89128d8f5558"
STATUS = "657dc32142f29319f93a7f75d46bad408ee4d3cce2a2f8010c9252a2d492c739"
STUDY = PUBLIC / "reading"
LOCAL = ROOT / "reading"
CARD = STUDY / "source.json"
MATRIX = LOCAL / "matrix.npy"
K = 240


def verified(path, pin):
    if not pin or sha(path) != pin:
        raise ValueError(f"Invalid digest for {path}")
    return read(path)


def files():
    files = sorted((DATA / "transliterations").glob("transliterations_saa*.csv"))
    if len(files) != 8:
        raise ValueError("Unexpected number of sequence collections")
    return files


def bind():
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=DATA, text=True).strip() != REVISION:
        raise ValueError("Expected published release")
    return {
        str(p): sha(p)
        for p in [
            Path(__file__).relative_to(Path.cwd()),
            STUDY / "plan.md",
            STUDY / "status.md",
            Path("research/stream_tablets.py"),
            SOURCES,
            ROOT / "fit.annotations.json",
            names()["train"],
            *files(),
        ]
    }


def identity(book):
    ref = verified(ROOT / "fit.annotations.json", book["selected"]["fit"]["annotation_sha"])
    published = list(read_csv(names()["train"]))
    labels = {}
    subset = Counter()
    for title, r in ref.items():
        for item in r["boxes"]:
            row = published[item["index"]]
            label = int(row["train_label"])
            assert label == item["label"] and row["tablet_CDLI"] == title
            subset[label] += 1
            value = row["mzl_label"]
            if labels.setdefault(label, value) != value:
                raise ValueError("Inconsistent reference class")
    assert sum(subset.values()) == 3080
    return labels, subset


def transitions(line_index, allowed, ids):
    counts = Counter()
    scores = np.zeros((K, K), np.int64)
    seen = set()
    keys = set()
    indices = set()
    for name, sequence in line_index.items():
        previous = None
        for pos, (status, sign, reference) in sorted(sequence.items()):
            if status not in allowed or sign < 1 or sign > K:
                previous = None
                continue
            if sign in ids and ids[sign] != reference:
                counts["conflicting_inventory"] += 1
                previous = None
                continue
            counts["positions"] += 1
            keys.add(sign)
            seen.add(name[0])
            if previous is not None and previous[0] + 1 == pos:
                indices.add(name)
                scores[previous[1] - 1, sign - 1] += 1
            previous = pos, sign
    pairs = int(scores.sum())
    shared = len(keys.intersection(ids))
    return scores, dict(
        **counts,
        types=len(keys),
        tablets=len(seen),
        shared=shared,
        usable_lines=len(indices),
        pairs=pairs,
        ordered_types=int(np.count_nonzero(scores)),
        eligible=bool(shared >= 64 and pairs >= 5000),
    )


def extract(paths, excluded):
    seen = set()
    groups = defaultdict(dict)
    counts = Counter()
    for path in paths:
        for item in read_csv(path):
            name = item["tablet_CDLI"]
            counts["inspected"] += 1
            if not NAME.fullmatch(name):
                counts["unnumbered"] += 1
                continue
            if name in excluded:
                counts["in_panel"] += 1
                continue
            addr = name, item["view_desc"], int(item["segm_idx"]), int(item["line_idx"])
            pos = int(item["pos_idx"])
            label = int(item["train_label"])
            status = int(item["status"])
            value = (status, label, item["mzl_label"])
            if pos in groups[addr]:
                counts["duplicate" if value == groups[addr][pos] else "conflict"] += 1
                groups[addr][pos] = (0, 0, "")
                continue
            groups[addr][pos] = value
            seen.add(name)
    assert seen.isdisjoint(excluded)
    return groups, dict(
        **counts, tablets=len(seen), lines=len(groups), photo_overlap=len(seen & excluded)
    )


def run():
    t = time.perf_counter()
    cg = cpu()
    if CARD.exists():
        raise FileExistsError(CARD)
    book = verified(SOURCES, PIN)
    bindings = bind()
    if sha(STUDY / "plan.md") != PLAN or sha(STUDY / "status.md") != STATUS:
        raise ValueError("different eligibility")
    blocked = {r["name"] for r in book["tablets"]}
    assert len(blocked) >= 68
    labels, n = identity(book)
    groups, audit = extract(files(), blocked)
    _, strict = transitions(groups, {2}, labels)
    mat, complete = transitions(groups, {1, 2}, labels)
    LOCAL.mkdir(exist_ok=True, parents=True)
    np.save(MATRIX, mat, allow_pickle=False)
    if bind() != bindings:
        raise ValueError("changed documents")
    counts = dict(
        fitted=sum(n.values()),
        labels=len(n),
        singletons=sum(k == 1 for k in n.values()),
        excluded=len(blocked),
        collections=len(files()),
    )
    write(
        CARD,
        dict(
            bindings=bindings,
            visual=counts,
            selection=audit,
            early=strict,
            full=complete,
            private=sha(MATRIX),
            resources=receipt(cg, t),
        ),
    )
    print(sha(CARD), counts, strict, complete)


def ready(pin):
    r = verified(CARD, pin)
    if bind() != r["bindings"] or sha(MATRIX) != r["private"] or not r["full"]["eligible"]:
        raise ValueError("Different sources or eligibility failed")
    x = np.load(MATRIX, allow_pickle=False)
    if x.shape != (K, K) or np.any(x < 0) or x.sum() != r["full"]["pairs"]:
        raise ValueError("Transition table does not match")
    return x


if __name__ == "__main__":
    run()
