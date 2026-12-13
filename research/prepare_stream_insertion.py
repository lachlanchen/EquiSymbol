"""Build a matched pair of optical subject tasks from original training turns."""

from __future__ import annotations
from collections import Counter
import math
import random
from time import perf_counter
import sys
from array import array
from bisect import bisect
from itertools import accumulate
from hashlib import sha256

import numpy as np

from radial.stream_codec import StreamCodec, USER, END
from radial.stream_dialogue import ID_MASK
from radial.stream_actions import Spellings
from radial.stream_raster import Tiles
from radial.stream_deictic import picture
from research.stream_phrase_requests import HAN, read_index, read_tokens, ASSETS, EVIDENCE, ROOT as BANK
from research.reserve_stream_insertion import (
    ROOT,
    PUB,
    verified,
    REGISTER,
    read,
    write,
    sha,
    h,
    receipt,
    cpu,
)
from research.stream_referent_books import entries, excluded
from research.stream_referent_pairs import DATA, check

PLAN = PUB / "training.md"
DATA_DOC = PUB / "training.json"
FIT = ROOT / "matched.npz"
PLANE = ROOT / "plane.npy"
PROJECT = ROOT / "text.json"
RULE = "22a1c4c18ce4c5ec76b5b6a055f3d6e845e3c56b7be1d022bf737e3c3ec6f747"
PRIOR = "d6cb5df004a83bd31d34f008e978d825b9fad03abc244bc8d075377583ed86ac"
CORPORA = (
    ("conversation", "belle"),
    ("curated", "alpaca-zh"),
    ("curated", "coig-translated"),
    ("curated", "coig-exam"),
    ("curated", "cqia-reviewed"),
    ("curated", "cqia-human"),
    ("curated", "crosswoz"),
)
SEED = 841602
BATCH = 192
N = 1 << 20
QUOTES = ("“”", "「」", "‘’", "『』", "《》", '""', "【】", "（）", "()", "''")


def state(pin):
    if not __debug__ or sha(PLAN) != RULE:
        raise ValueError("Expected the locked curriculum")
    doc, _ = verified(pin)
    controls = {
        str(k): sha(k)
        for k in (
            ASSETS / "bytes.json",
            "research/stream_turns.py",
            "research/stream_phrase_requests.py",
            "research/stream_referent_books.py",
            "research/stream_referent_pairs.py",
            "radial/stream_deictic.py",
            "radial/stream_spot.py",
            *(EVIDENCE / "chat" / (folder + ".json") for folder, name in CORPORA),
        )
    }
    return dict(
        sources=controls,
        reservation=sha(REGISTER),
        prior=PRIOR,
        plan=RULE,
        code=sha(__file__),
        roster=doc["queries"],
    )


def turns(codec, folder, name):
    root = BANK / "chat" / folder / name
    bindings = read(EVIDENCE / "chat" / (folder + ".json"))["files"]
    for ext in ("idx", "u16"):
        f = root / ("fit." + ext)
        assert sha(f) == bindings[name + "/" + f.name]
    table = read_index(root, "fit")
    flat = read_tokens(root, "fit")
    kept = {}
    for r in table:
        start = int(r["offset"])
        tokens = (flat[start : start + int(r["n"])] & ID_MASK).tolist()
        for i, tag in enumerate(tokens):
            if tag != USER:
                continue
            stop = tokens.index(END, i + 1)
            s = " ".join(codec.decode(tokens[i + 1 : stop]).split())
            if len(s) < 8 or not s.isprintable() or 2 * len(HAN.findall(s)) < len(s):
                continue
            if s not in kept:
                kept[s] = None
            if len(kept) >= 524288:
                return list(kept)
    return list(kept)


def sources():
    codec = StreamCodec.load(ASSETS / "bytes.json")
    sets = {}
    for folder, name in CORPORA:
        sets[name] = turns(codec, folder, name)
        print(name, len(sets[name]), flush=True)
    return sets


def make(rng, context, subject):
    if len(context) > 80:
        ix = rng.randrange(len(context) - 79)
        context = context[ix : ix + 80]
    pos = rng.randrange(len(context) + 1)
    width = rng.randrange(1, 4) if rng.randrange(2) else 0
    left, right = context[:pos], context[pos + width :]
    a, b = rng.choice(QUOTES) if rng.randrange(4) == 0 else ("", "")
    seen = left + a + subject + b + right
    pool = list(left + right)
    rng.shuffle(pool)
    s = "".join(pool)
    scrambled = s[:pos] + a + subject + b + s[pos:]
    return seen, scrambled, pos + len(a)


def eligible(p, q, w, idx, blocked):
    """Allow repeated non-subject ink but exclude even overlapping second matches."""
    if any(s.find(w) != idx or s.find(w, idx + 1) != -1 for s in (p, q)):
        return False
    return all(h(s) not in blocked for s in (p, q))


def candidates(previous):
    blocked = excluded()
    vocab, roles = entries(blocked)
    assert sha256("\n".join(repr(x[:2]) for x in vocab).encode()).hexdigest() == previous["vocabulary"]
    pools = [[vocab[i][0] for i in roles["fit", k] if len(vocab[i][0]) <= 12] for k in ("han", "latin")]
    assert all(pools) and all(len(s) == 1 for s in pools[0])
    return pools, blocked[1]


def draw(turn_bank, subjects, blocked, mapping, held):
    keys = list(turn_bank)
    mass = list(accumulate(math.sqrt(len(t)) for t in turn_bank.values()))
    assert mass[-1] > 0
    offsets, raw, permuted = (array("I") for _ in range(3))
    assert raw.itemsize == 4
    rejected = 0
    used = Counter()
    common = Counter()
    rng = random.Random(SEED)
    tokens = Counter()
    unique = set()
    exposed = set()
    for n in range(N):
        while True:
            k = keys[bisect(mass, rng.random() * mass[-1])]
            sent = rng.choice(turn_bank[k])
            w = rng.choice(subjects[int(n % 8 == 7)])
            p, q, idx = make(rng, sent, w)
            if eligible(p, q, w, idx, blocked):
                break
            rejected += 1
        assert (
            idx >= 0
            and idx + len(w) <= len(p)
            and len(p) == len(q) <= 94
            and p[idx : idx + len(w)] == q[idx : idx + len(w)] == w
        )
        offsets.extend((len(raw), len(p), idx, idx + len(w) - 1))
        raw.extend(mapping.setdefault(c, len(mapping)) for c in p)
        permuted.extend(mapping[c] for c in q)
        used[k] += 1
        unique.add(w)
        overlaps = set(p[:idx] + p[idx + len(w) :]) & held
        exposed.update(overlaps)
        common["background_includes_panel_character"] += bool(overlaps)
        common["identical"] += p == q
        tokens[k] += len(p)
        if not (n + 1) % 131072:
            print("insertions", n + 1, len(raw), len(mapping), flush=True)
    assert len(permuted) == len(raw) and not unique & held
    np.savez(
        FIT,
        row=np.frombuffer(offsets, dtype="<u4").reshape(-1, 4),
        intact=np.frombuffer(raw, dtype="<u4"),
        shuffled=np.frombuffer(permuted, dtype="<u4"),
    )
    return dict(
        requests=N,
        rejected=rejected,
        subjects=len(unique),
        held_in_background=len(exposed),
        counts=used,
        positions=len(raw),
        tokens=tokens,
        **common,
    )


def extend(mapping):
    index = read(DATA / "map.json")
    before = len(index)
    assert len(mapping) >= before
    more = sorted((v, k) for k, v in mapping.items() if v >= before)
    assert [a for a, _ in more] == list(range(before, len(mapping)))
    text = [c for _, c in more]
    painter = Spellings(Tiles.load())
    extra = np.empty((len(text), 512), dtype="<f4")
    for i, c in enumerate(text):
        extra[i] = picture(painter.cell(c))
    assert np.isfinite(extra).all()
    np.save(PLANE, extra)
    write(PROJECT, text)
    return len(text)


def schedule(seed, ws):
    rng = np.random.Generator(np.random.PCG64(seed))
    blocks = []
    for n in range(16, 97, 16):
        idx = np.flatnonzero((ws > n - 16) & (ws <= n))
        rng.shuffle(idx)
        for j in range(0, len(idx), BATCH):
            blocks.append((n, idx[j : j + BATCH]))
    rng.shuffle(blocks)
    return blocks


def check_data(pin):
    if not __debug__ or sha(DATA_DOC) != pin:
        raise ValueError("Unknown insertion bank")
    d = read(DATA_DOC)
    assert d["state"] == state(d["state"]["reservation"]) and d["seed"] == SEED
    for f in (FIT, PLANE, PROJECT):
        assert sha(f) == d["files"][f.name]
    return d


def main(pin):
    now = perf_counter()
    root = cpu()
    assert not any(f.exists() for f in (FIT, DATA_DOC, PLANE, PROJECT))
    sc = state(pin)
    previous = check(PRIOR)
    subjects, blocked = candidates(previous)
    blocked.update(r["digest"] for r in read(REGISTER)["cases"])
    # Family exclusion keys are known before any continuation. This set is
    # for background-exposure counts only and never enters the visual model.
    from research.stream_referents import ANSWERS, RESERVE

    assert sha(ANSWERS) == read(RESERVE)["answers"]
    held = {g["raw"]["c"] for g in read(ANSWERS)["entries"]}
    assert len(held) == 256 and not set(subjects[0]) & held
    print("eligible", list(map(len, subjects)), len(blocked), flush=True)
    corpora = sources()
    index = read(DATA / "map.json")
    tiles = {c if isinstance(c, str) else ("image", i): i for i, c in enumerate(index)}
    assert len(tiles) == len(index)
    doc = draw(corpora, subjects, blocked, tiles, held)
    n = extend(tiles)
    with np.load(FIT) as a:
        steps = len(schedule(SEED + 1, a["row"][:, 1].astype(int)))
    write(
        DATA_DOC,
        dict(
            state=sc,
            turns={k: len(v) for k, v in corpora.items()},
            seed=SEED,
            subjects=list(map(len, subjects)),
            draws=doc,
            new_cells=n,
            original=len(index),
            steps=steps,
            files={f.name: sha(f) for f in (FIT, PLANE, PROJECT)},
            resources=receipt(root, now),
        ),
    )
    check_data(sha(DATA_DOC))
    print("closed", sha(DATA_DOC), steps, n)


if __name__ == "__main__":
    main(*sys.argv[1:])
