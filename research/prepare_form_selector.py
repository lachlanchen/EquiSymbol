"""Train/dev address examples. No held questions enter the optimizer files."""

from __future__ import annotations

import sys
import random
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from opencc import OpenCC

from radial import form_ink as ink, form_order as order
from research import chronicle_sources as src
from research import chronicle_requests as corpus
from research import chronicle_prompts as held
from research import form_instructions as gen
from radial.stream_shelf import file_hash

HERE = corpus.HERE
PUBLIC = corpus.PUBLIC
TRAIN = corpus.SOURCE / "exercises/fit.jsonl"
DATA = HERE / "lessons.npz"
SEAL = PUBLIC / "training.json"
N = 393216
DEV = 2048
LEARNING = {
    TRAIN: "8f1e9552f3160abd45933774107f1aae3c8e1f98c9269db43a0f627f71acecdf",
    PUBLIC / "learning.md": "67df7530562128d87acbc664832a14b3e662245719e53df83e7ff4082e690bcc",
    Path(
        "research/form_instructions.py"
    ): "e8e00c7d607f28297216a4c8859aecc0cd43fbd713183ff81602f7e6b797c65c",
}
SEED = 734519


def scrub(pattern):
    return "".join(c for c in pattern.casefold() if c.isalnum() or c == "§")


def withheld(rows):
    exclusion = {scrub(q) for q in held.possible()}
    for v in rows:
        s = v["question"]
        at = v["at"]
        p = s[:at] + "§" + s[at + 1 :]
        if len(p) > 1:
            exclusion.add(scrub(p))
        if v["split"] == "legacy":
            exclusion.add(scrub("§" + s[2:]))
    # A bare question necessarily reduces to the same marker. Its subject is disjoint.
    return exclusion - {"§"}


def heading_ok(c, unavailable, blocked):
    if len(c) != 1 or c in blocked or corpus.prior(c):
        return False
    try:
        v = ink.print_cell(c)
    except ValueError:
        return False
    return v not in unavailable


def original(blocked, unavailable, mask, out):
    with TRAIN.open() as f:
        for row in map(json.loads, f):
            x, q = row["head"], row["question"]
            if (
                row["subject"] is not None
                or row["kind"] not in ("single", "pair", "series")
                or len(x) != 1
                or q.count(x) != 1
            ):
                continue
            out["named"] += 1
            if not heading_ok(x, unavailable, blocked):
                out["head"] += 1
                continue
            pattern = q.replace(x, "§")
            if len(q) > ink.MAXLEN or scrub(pattern) in mask:
                out["prompt"] += 1
                continue
            try:
                for v in set(q):
                    ink.print_cell(v)
            except ValueError:
                out["missing"] += 1
                continue
            want = [ink.NAMES.index(c) for c in row["requested"]]
            present = [ink.NAMES.index(c) for c in row["order"]]
            assert (
                set(want) <= set(present) and 0 < len(want) == len(set(want)) and 1 <= len(present) <= 6
            )
            assert row["kind"] != "series" or sorted(present) == want
            yield (
                x,
                pattern,
                present,
                want,
                "archive_" + row["kind"],
                int(sum(ord(c) > 0x2FFF for c in q) > 3),
            )


def encode(row, order_keys, inverse, codes):
    x, p, present, want, _, _ = row
    assert p.count("§") == 1 and len(p) <= ink.MAXLEN
    at = p.index("§")
    text = p[:at] + x + p[at + 1 :]
    labels = tuple(inverse[i] for i in want)
    words = []
    for c in text:
        if c not in codes:
            codes[c] = len(codes) + 1
        words.append(codes[c])
    return at, words, [int(i in present) for i in order_keys], labels, order.RANK[labels]


def synthetic(rand, subjects, cc, mask, counters):
    x = rand.choice(subjects)
    while True:
        if rand.random() < 0.43:
            present = sorted(rand.sample([0, 1, 4], rand.randint(1, 3)))
        else:
            present = sorted(rand.sample(range(6), rand.randint(1, 6)))
        pattern, wanted, kind, lang = gen.make(rand, present, cc)
        if len(pattern) > ink.MAXLEN or scrub(pattern) in mask:
            counters["redrawn"] += 1
            continue
        return x, pattern, present, wanted, kind, lang


def split_heads(used):
    eligible = {chr(i) for i in range(0x4E00, 0xA000) if chr(i) not in used and not corpus.prior(chr(i))}
    return sorted(eligible, key=lambda x: corpus.rank(x, "chronicle-training-v1/"))


def encode_data(past, generated, dev, blocked, mask, unavailable, deployed):
    rand = random.Random(SEED)
    cc = OpenCC("s2t")
    keys = tuple(ink.print_cell(c) for c in ink.TITLES)
    canon = order.orient(keys)
    inverse = tuple(canon.index(i) for i in range(6))
    images = np.zeros((N + DEV, ink.MAXLEN), np.uint16)
    sizes = np.empty(N + DEV, np.uint16)
    available = np.empty((N + DEV, 6), np.uint8)
    position = np.empty(N + DEV, np.int16)
    actions = np.full((N + DEV, 7), -1, np.int8)
    ranks = np.empty(N + DEV, np.int16)
    codes = {}
    types = Counter()
    stats = Counter()
    subjects = set()
    overlaps = Counter()
    repeats = Counter()
    for i in range(N + DEV):
        if i < len(past):
            row = past[i]
        else:
            row = synthetic(rand, generated if i < N else dev, cc, mask, stats)
        x, p, present, want, kind, lang = row
        at, words, occ, labels, rank = encode(row, canon, inverse, codes)
        words_n = len(words)
        images[i, :words_n] = words
        sizes[i] = words_n
        available[i] = occ
        position[i] = at
        actions[i, : len(labels) + 1] = (*labels, 6)
        ranks[i] = rank
        if i >= N:
            continue
        subjects.add(x)
        types[kind + ("_zh" if lang else "_en")] += 1
        stats["incidental_subject"] += int(x in p)
        stats["absent_stage"] += int(bool(set(want) - set(present)))
        stats["above_two"] += int(len(want) > 2)
        matches = [v for v in p if v in deployed]
        stats["incidental_queries"] += int(bool(matches))
        overlaps.update(matches)
        repeats[len(want)] += 1
    assert subjects.isdisjoint(blocked) and subjects.isdisjoint(dev)
    assert all(heading_ok(x, unavailable, blocked) for x in subjects)
    assert len(codes) < 65535 and np.count_nonzero(images) == sizes.sum()
    table = ink.stack([bytes(1024)] + [ink.print_cell(c) for c in codes])
    header = ink.stack([keys[j] for j in canon])
    np.savez_compressed(
        DATA,
        cells=images,
        counts=sizes,
        available=available,
        position=position,
        actions=actions,
        ranks=ranks,
        palette=table,
        headers=header,
    )
    return dict(
        stats=stats,
        kinds=types,
        subjects=len(subjects),
        counts=dict(repeats),
        subject_fingerprint=src.sha("".join(sorted(subjects)).encode()),
        dev_fingerprint=src.sha("".join(sorted(dev)).encode()),
        incidental_glyphs=len(overlaps),
        incidental_total=sum(overlaps.values()),
        header_incidental=len(deployed.intersection(ink.TITLES)),
        longest=int(sizes.max()),
        mean=float(sizes[:N].mean()),
        printed=len(codes),
        total_cells=int(sizes[:N].sum()),
        pixels_sha256=src.sha(table.tobytes()),
        header=src.sha(header.tobytes()),
    )


def inputs(pin):
    corpus.assert_hash(SEAL, pin)
    receipt = src.unpack(SEAL)
    for path, sig in receipt["files"].items():
        corpus.assert_hash(Path(path), sig)
    return receipt


def prepare(pin):
    t = time.perf_counter()
    if SEAL.exists() or DATA.exists():
        raise FileExistsError("Preserve previous training assets")
    for f, sig in LEARNING.items():
        corpus.assert_hash(f, sig)
    release = corpus.held(pin)
    rows = src.unpack(corpus.PRIVATE)
    mask = withheld(rows)
    deployed = corpus.seen(release["plates"])
    blocked = set(deployed)
    blocked.update(v["question"][v["at"]] for v in rows)
    pool = split_heads(blocked)
    available = pool[128:]
    unavailable = {ink.print_cell(c) for c in blocked if corpus.forms(c)}
    dev = [x for x in pool[:128] if heading_ok(x, unavailable, blocked)]
    assert len(dev) == 128
    unavailable.update(ink.print_cell(c) for c in dev)
    blocked.update(dev)
    out = Counter()
    archive = list(original(blocked, unavailable, mask, out))
    allowed = sorted({z[0] for z in archive})
    rare = [c for c in available if heading_ok(c, unavailable, blocked)]
    extras = allowed + allowed + rare
    assert len(archive) >= 4000 and len(extras) > 10000
    print("source", out, len(archive), len(allowed), len(extras), flush=True)
    report = encode_data(archive, extras, dev, blocked, mask, unavailable, deployed)
    files = {
        str(p): file_hash(p)
        for p in [
            *LEARNING,
            corpus.RESERVE,
            Path("research/chronicle_requests.py"),
            Path("radial/form_ink.py"),
            Path("radial/form_order.py"),
            Path(__file__),
            DATA,
        ]
    }
    meta = dict(
        files=files,
        reservation=pin,
        n=N,
        development=DEV,
        seed=SEED,
        archive_included=len(archive),
        original=out,
        blocked=len(blocked),
        excluded_patterns=len(mask),
        seconds=time.perf_counter() - t,
        **report,
    )
    src.save(SEAL, meta)
    print("ready", file_hash(SEAL), report, flush=True)


if __name__ == "__main__":
    prepare(sys.argv[1])
