"""Parallel books of visual exercises. Each row pair shares its subjects, batch and targets."""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from hashlib import sha256
import re
import sys
from random import Random
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import save_file
from radial.stream_actions import Spellings
from radial.stream_raster import Tiles
from radial.stream_spot import Finder, LIMIT, features
from research.stream_spot_data import Encoded, epoch, SEED, EPOCHS, partition, HAN
from research.stream_phrase_requests import request, surround, extra, versus
from research.stream_phrase_data import DIR as PREVIOUS
from research.stream_transfer_sources import (
    DIR,
    PUB,
    HOME,
    BASE,
    restrictions,
    save,
    verified,
    DUPLICATES as DATA,
)
from research.stream_teacher_frames import ACCEPT, REPORT, RAW, GROUPS, A, B, pins
from research.stream_history_pairs import h
from research.stream_shelf import scan, SHELF
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

ARMS = ("matched", "student")
AUDIT = PUB / "verification.json"
FIT = PUB / "fit.json"
FOLDER = HOME / "fit"
TREATMENT = 419825
COUNTS = (5, 3, 2, 2, 2, 2)
PAIRS = 65536 * sum(COUNTS)
ALPHABETIC = re.compile("[A-Za-z]+")
BRACKETS = ('""', "''", "“”", "‘’", "「」", "『』", "《》", "()", "（）", "【】", "[]", "〈〉", "**")


def closure(common, teaching):
    if not teaching or sha(REPORT) != teaching or not common or sha(BASE) != common:
        raise ValueError("Missing common books or frame receipt")
    rec = read(REPORT)
    assert (
        rec["ready"]
        and rec["code"] == pins()
        and rec["frames"] == sha(ACCEPT)
        and rec["raw"] == sha(RAW)
    )
    return dict(common=common, teacher=teaching, program=sha(__file__))


def verify(pin):
    if not pin or sha(DATA) != pin:
        raise ValueError("wrong bank pin")
    meta = read(DATA)
    old = meta["inputs"]
    assert closure(old["common"], old["teacher"]) == old
    verified(old["common"])
    for file, s in meta["files"].items():
        if sha(DIR / file) != s:
            raise ValueError("Changed exercise book " + file)
    return meta


def eligible():
    blocked, held, absent = restrictions()
    ans = []
    groups = defaultdict(list)
    for name, page in scan(SHELF / "fit.db"):
        if partition(page, blocked) != "fit" or h(name) in absent:
            continue
        i = len(ans)
        w = page.head
        if len(w) == 1 and HAN.search(w):
            groups["han"].append(i)
        if ALPHABETIC.fullmatch(w):
            groups["latin"].append(i)
        groups["all"].append(i)
        ans.append((w, page.group))
    return ans, groups, held


class Position:
    # The original versus() draws the referent first.
    def __init__(self, rng, pos):
        self.rng = rng
        self.pos = pos

    def randrange(self, n):
        assert n == 2 and self.pos in (0, 1)
        answer = self.pos
        self.pos = None
        return answer

    def __getattr__(self, key):
        return getattr(self.rng, key)


def punct(s, z):
    for hole in (A, B):
        if hole not in s:
            continue
        lft, rgt = s.split(hole)
        lft = lft.rstrip()
        rgt = rgt.lstrip()
        if lft and rgt and lft[-1] + rgt[0] in BRACKETS:
            lft, rgt = lft[:-1], rgt[1:]
        else:
            lft, rgt = s.split(hole)
        if z:
            lft, rgt = lft.rstrip(), rgt.lstrip()
        s = lft + hole + rgt
    return s


def fill(s, z, g, x, y, remove):
    if remove:
        s = punct(s, z)
    if g < 4:
        assert A in s and B not in s
        return s.replace(A, x)
    first, second = (x, y) if g == 4 else (y, x)
    a, b = s.split(A)
    b, c = b.split(B)
    return a + first + b + second + c


def exercises(tables, alphabet):
    entries, groups, held = eligible()
    controls = extra()
    noise = [v[len(v) // 10 :] for v in controls]
    teacher = read(ACCEPT)
    bank = defaultdict(list)
    for idx, item in enumerate(teacher):
        bank[tuple(item["index"][:2])].append(idx)
    rng = Random(TREATMENT)
    log = array("i")
    duplicates = {k: set() for k in ARMS}
    seen = Counter()
    joint = sha256()
    chars = Counter()
    for task, units in enumerate(COUNTS):
        for j in range(units * 65536):
            z = j % 2
            role = "han" if task == 0 else "latin" if task == 1 else "all"
            both = task >= 4
            if both:
                role = ("latin", "han")[(j // 2) % 2]
            pool = groups[role]
            for attempt in range(200):
                target = rng.choice(pool)
                x, family = entries[target]
                other = -1
                y = ""
                if both:
                    other = rng.choice(pool)
                    y, their = entries[other]
                    if family == their or x == y:
                        seen["same_family"] += 1
                        continue
                    force = Position(rng, task - 4)
                    original = versus(x, y, z, force)
                    assert force.pos is None
                else:
                    original = request(x, z, bool(len(x) == 1 and HAN.search(x)), False, rng)
                matched = surround(original, z, False, rng, noise, small=both or task == 2)
                number = rng.choice(bank[z, task])
                remove = int(rng.random() < 0.75)
                student = fill(teacher[number]["frame"], z, task, x, y, remove)
                pair = (matched, student)
                if min(map(len, pair)) == 0 or max(map(len, pair)) > LIMIT:
                    seen["length"] += 1
                    continue
                if not all(x in q and y in q for q in pair):
                    seen["missing"] += 1
                    continue
                digests = [h(q) for q in pair]
                if held.intersection(digests):
                    seen["held_collision"] += 1
                    continue
                for arm, s, d in zip(ARMS, pair, digests, strict=True):
                    assert tables[arm].push(family, s, None, x, GROUPS[task], role, z, alphabet, held)
                    duplicates[arm].add(bytes.fromhex(d))
                    chars[arm] += len(s)
                log.extend((target, other, number, remove))
                joint.update(x.encode() + b"\0")
                seen["same_text"] += int(matched == student)
                seen["unwrapped_draw"] += remove
                break
            else:
                raise RuntimeError("pair sampling failed")
        print("task", GROUPS[task], len(log) // 4, chars, flush=True)
    assert len(log) == PAIRS * 4
    items = np.frombuffer(log, dtype=np.int32).reshape(-1, 4)
    np.save(DIR / "pairs.npy", items, allow_pickle=False)
    return dict(
        seed=TREATMENT,
        pools={k: len(v) for k, v in groups.items()},
        titles=joint.hexdigest(),
        distinct={k: len(v) for k, v in duplicates.items()},
        counts=seen,
        unpadded=chars,
    )


def palette(names):
    ids = "".join(names)
    assert all(names[c] == n for n, c in enumerate(ids))
    painter = Spellings(Tiles.load())
    unique = set()
    digest = sha256(b"folio/1")
    batches = []
    for i in range(0, len(ids), 512):
        b = ids[i : i + 512].encode()
        sheet = painter.render(b)
        assert painter.bytes(sheet) == b
        batches.append(features(sheet.cells, "ink").numpy())
        for tile in sheet.cells:
            unique.add(tile.digest)
            digest.update(bytes.fromhex(tile.digest))
    ink = np.concatenate(batches)
    assert len(unique) == len(ink) == len(ids)
    np.savez(DIR / "palette.npz", ink=ink, chars=np.fromiter(map(ord, ids), np.int32))
    return dict(cells=len(ids), pixels=digest.hexdigest(), aliases=len(ids) - len(set(map(bytes, ink))))


def schedule(label):
    with np.load(DIR / f"{label}.npz") as bank:
        lengths = bank["row"][:, 1].copy()
    if label == "fit":
        extras = []
        for arm in ARMS:
            with np.load(DIR / f"{arm}.npz") as add:
                extras.append(add["row"][:, 1].copy())
        lengths = np.concatenate((lengths, np.maximum(*extras)))
    rows = np.stack((np.zeros_like(lengths), lengths), axis=-1)
    out = []
    for i in range(EPOCHS if label == "fit" else 1):
        order, shape = epoch(rows, SEED + i if label == "fit" else None)
        assert len(order) == len(lengths)
        np.savez(DIR / f"{label}{i}.npz", order=order, shape=shape)
        out.append(
            dict(
                rows=len(order), steps=len(shape), padded=int(shape[:, 0] @ shape[:, 2].astype("int64"))
            )
        )
    return out


def main(common, teaching):
    cg = cpu()
    t = perf_counter()
    assert not DATA.exists() and not (DIR / "pairs.npy").exists()
    bound = closure(common, teaching)
    original = verified(common)
    names = {c: i for i, c in enumerate(read(DIR / "alphabet.json"))}
    tables = {k: Encoded() for k in ARMS}
    log = exercises(tables, names)
    assert tables["matched"].family == tables["student"].family
    extra_info = {k: save(table, k, names) for k, table in tables.items()}
    del tables
    images = palette(names)
    plan = {k: schedule(k) for k in ("dev", "fit")}
    assert plan["fit"][0]["rows"] == original["splits"]["fit"]["questions"] + PAIRS
    torch.manual_seed(SEED)
    net = Finder()
    weights = "initial.safetensors"
    save_file(net.state_dict(), DIR / weights)
    assert sha(DIR / weights) == sha(PREVIOUS / weights)
    assert closure(common, teaching) == bound
    write(
        DATA,
        dict(
            inputs=bound,
            training=log,
            extra=extra_info,
            scheduled=plan,
            palette=images,
            initial=sha(DIR / weights),
            params=sum(p.numel() for p in net.parameters()),
            files={p.name: sha(p) for p in sorted(DIR.iterdir())},
            resources=receipt(cg, t),
        ),
    )
    print(sha(DATA), log, plan, images, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
