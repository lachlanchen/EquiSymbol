"""Both variants come from the same sealed interleaved *training* requests."""

from __future__ import annotations
from collections import Counter
from functools import lru_cache
from pathlib import Path
import os
import time
import sys
import hashlib

import numpy as np
from PIL import Image

from radial.stream_tape import Joint
from radial.stream_actions import Alphabet
from radial.stream_folio import Glyph, Folio
from radial.stream_foreign_words import FIRST, bind, native_message, output
from radial.stream_local_words import Bound, realize
from radial.stream_visual_slots import ASSETS as PARTNER, PIN as IDENTITY
from research.stream_legend import ROOT, EVIDENCE, sha, write, read
from research.stream_mixed_material import DIRECTORY, language, verified, TASKS, N

SOURCE = "69eb04bdbf3f60aa1c047a77ffbc5fa23929e33df7002bbc681f84540c34fe32"
PLAN = "338cc74c045fcde64c9406c499f3079980649e53bd518da3105c6d6122dc2eda"
LOCAL = ROOT / "local-vocabulary"
PUBLIC = EVIDENCE / "local-vocabulary"
ROSTER = PUBLIC / "roster.json"
ARMS = ("direct", "handles")
PARTS = ("fit", "dev")
BIND = (
    "radial/stream_foreign_words.py",
    "radial/stream_local_words.py",
    "radial/stream_visual_slots.py",
    "radial/stream_actions.py",
    "radial/stream_tape.py",
    "research/stream_mixed_material.py",
    "research/stream_foreign_material.py",
)
INDEX = np.dtype(
    [
        ("row", "<u4"),
        ("task", "u1"),
        ("zh", "u1"),
        ("object", "<u4"),
        ("distinct", "u1"),
        ("positions", "u1"),
    ]
    + [
        (f"{k}_{a}", "<u4" if a == "start" else "<u2")
        for k in ARMS
        for a in ("start", "question", "answer")
    ]
)


def check():
    if sha(PUBLIC / "plan.md") != PLAN or sha(PARTNER) != IDENTITY:
        raise ValueError("unregistered source")
    verified(SOURCE)
    return {p: sha(p) for p in BIND}


def lexicons():
    _, ordinary = language()
    other = Joint(Alphabet.qwen(ordinary.alphabet.spelling))
    return ordinary, other


def selection(part, fixture):
    rows = np.load(DIRECTORY / (part + ".npy"), allow_pickle=False)
    objects = np.memmap(DIRECTORY / (part + ".u32"), "<u4", "r")
    source = np.memmap(DIRECTORY / (part + ".v.u16"), "<u2", "r")
    assert np.bincount(rows["task"]).tolist() == list(N) if part == "fit" else len(rows) == 3072
    for i in range(len(TASKS)):
        selected = np.flatnonzero(rows["task"] == i)
        limit = len(selected) // 4 if part == "fit" else len(selected)
        if fixture:
            limit = min(24, limit)
        for ix in selected[:limit]:
            r = rows[ix]
            x, n, m, p, v = map(int, (r["vstart"], r["vprompt"], r["vreply"], r["object"], r["unique"]))
            a = Bound(
                tuple(source[x : x + n].tolist()),
                tuple(source[x + n : x + n + m].tolist()),
                tuple(objects[p : p + v].tolist()),
            )
            assert len(a.positions) == r["positions"]
            yield int(ix), int(r["task"]), int(r["zh"]), a


def material(native, q, folder, part, inks, fixture=False):
    lookup = lru_cache(maxsize=32768)(q.alphabet.encode)
    idx = []
    checks = Counter()
    tasks = Counter()
    symbols = set()
    counts = {k: Counter() for k in ARMS}
    objects = []
    files = {k: (folder / (part + "." + k)).open("wb") for k in ARMS}
    ledger = hashlib.sha256()
    try:
        for ix, task, zh, before in selection(part, fixture):
            message = native_message(native, before)
            both = []
            for kind in ARMS:
                r = bind(lookup, message, handles=kind == "handles")
                if r.objects != before.objects or len([k for k in r.prompt if k >= FIRST]) != len(
                    before.positions
                ):
                    raise ValueError("unaligned source")
                packet = files[kind]
                both.append(r)
                packet.write(np.array((*r.prompt, *r.target), "<u4").tobytes())
                c = counts[kind]
                c["input"] += len(r.prompt)
                c["targets"] += len(r.target)
                c["visual_target_slots"] += sum(k >= FIRST for k in r.target)
                c["max_sequence"] = max(c["max_sequence"], len(r.prompt) + len(r.target) - 1)
                c["max_reply"] = max(c["max_reply"], len(r.target))
            if len(idx) % 128 == 0 or fixture:
                # Communication check using real normalized bitmaps, retaining
                # separate original occurrence identities in the index.
                pool = Folio(
                    tuple(Glyph.from_image(Image.fromarray(255 - inks[j])) for j in before.objects)
                )
                truth = realize(native, pool, before.target)
                for kind, variant in zip(ARMS, both, strict=True):
                    v = output(q, native, pool, variant.target, handles=kind == "handles")
                    if not (
                        v.valid_utf8
                        and truth.stop == v.stop == "eos"
                        and v.addresses == truth.addresses
                        and v.visual.fingerprint == truth.visual.fingerprint
                    ):
                        raise ValueError(("projection drift", ix))
                    checks[kind] += 1
                    ledger.update(bytes.fromhex(v.visual.fingerprint))
            idx.append(
                (
                    ix,
                    task,
                    zh,
                    len(objects),
                    len(before.objects),
                    len(before.positions),
                    *[
                        v
                        for k, o in zip(ARMS, both, strict=True)
                        for v in (
                            files[k].tell() // 4 - len(o.prompt) - len(o.target),
                            len(o.prompt),
                            len(o.target),
                        )
                    ],
                )
            )
            tasks[TASKS[task]] += 1
            objects.extend(before.objects)
            symbols.update(before.objects)
    finally:
        for f in files.values():
            f.close()
    index = np.array(idx, INDEX)
    np.save(folder / (part + ".npy"), index, allow_pickle=False)
    np.array(objects, "<u4").tofile(folder / (part + ".objects"))
    return dict(
        tasks=dict(tasks),
        modes={k: dict(v) for k, v in counts.items()},
        requests=len(idx),
        verified=dict(checks),
        sample_hash=ledger.hexdigest(),
        pictures=len(symbols),
        occurrences=int(index["positions"].sum()),
        maximum_occurrences=int(index["positions"].max()),
        max_objects=int(index["distinct"].max()),
    ), symbols


def authenticate(pin):
    if not pin or sha(ROSTER) != pin:
        raise ValueError("wrong partner roster")
    r = read(ROSTER)
    if (
        r["source"] != SOURCE
        or r["bindings"] != check()
        or not all(sha(LOCAL / k) == v for k, v in r["assets"].items())
    ):
        raise ValueError("training data shifted")
    return r


def prepare(fixture):
    from tempfile import TemporaryDirectory

    start = time.perf_counter()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("no GPU needed")
    if not fixture and ROSTER.exists():
        raise FileExistsError(ROSTER)
    bind = check()
    native, partner = lexicons()
    stage = {}
    retained = set()
    inks = np.load(DIRECTORY / "ink.npy", mmap_mode="r", allow_pickle=False)
    if not fixture:
        LOCAL.mkdir(exist_ok=True, parents=True)
    assets = {}
    with TemporaryDirectory() as t:
        folder = Path(t) if fixture else LOCAL
        for part in PARTS:
            record, ids = material(native, partner, folder, part, inks, fixture)
            if ids & retained:
                raise ValueError("shared source bitmap")
            retained |= ids
            if not fixture and record["requests"] != {"fit": 49152, "dev": 3072}[part]:
                raise ValueError("scope changed")
            stage[part] = record
            for k in ("npy", "objects", *ARMS):
                name = part + "." + k
                assets[name] = sha(folder / name)
            print(part, record, flush=True)
        if not fixture:
            assert bind == check()
            write(
                ROSTER,
                dict(
                    source=SOURCE,
                    plan=PLAN,
                    base=IDENTITY,
                    bindings=bind,
                    cohorts=stage,
                    assets=assets,
                    drawings=len(retained),
                    seconds=time.perf_counter() - start,
                ),
            )
            print("registered", sha(ROSTER), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["prepare"], ["fixture"]):
        raise SystemExit("expected fixture or prepare")
    prepare(sys.argv[1] == "fixture")
