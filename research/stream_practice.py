"""Hash-bound original practice masks, validation correspondence and teacher inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import time
import sys
import resource
import cv2
import numpy as np

from research.stream_cursive_sources import OUTPUT, LOCAL, FOLDS, enroll
from research.stream_atlas_training import load as omni, PIN
from research.stream_legend import read, write, sha

SOURCE = "f9835fca6154738d5a6d3af2f1947d70dbf74b98b0f35a540050b112a3dd7a6d"
CHECK = "b33a3b99267556ef91a458e338f0094f95dc35c14e35309023ef93df370b47b2"
STROKE = "bb543deb878b06df631b4eb3868e8d652798df6c27d87e803b6bb82e2b4a2352"
PLAN = OUTPUT / "metric.md"
MANIFEST = OUTPUT / "inputs.json"
FILE = LOCAL / "practice.npz"
STEPS = 12288
BATCH = 128
TESTS = 10
ARMS = ("rehearsal", "cursive", "transfer")
BIND = [
    __file__,
    "research/stream_atlas_training.py",
    "research/stream_cursive_sources.py",
    "research/stream_alphabets.py",
    "radial/stream_atlas.py",
    "evidence/stream-v1/handwriting/nccu_check.json",
    "evidence/stream-v1/handwriting/cursive.json",
    "evidence/stream-v1/atlas/fit.json",
    str(PLAN),
]


def same(x):
    return sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def pins():
    return {f.split("/research/")[-1] if f == __file__ else f: sha(f) for f in BIND}


def lookup_tables(data, seed, trials=TESTS):
    groups = defaultdict(list)
    for j, r in enumerate(data):
        groups[r["label"]].append(j)
    names = list(groups)
    multi = [k for k, v in enumerate(groups.values()) if len(v) > 1]
    if len(multi) < 192:
        raise ValueError("Too few repeated identities")
    random = np.random.default_rng(seed)
    trials_out = []
    for k in multi:
        candidates = np.delete(np.arange(len(names)), k)
        for t in range(trials):
            where = random.integers(8)
            table = np.insert(random.choice(candidates, 15, replace=False), where * 2, k)
            addresses = [random.choice(groups[names[z]]) for z in table]
            a, b = random.choice(groups[names[k]], 2, replace=False)
            addresses[2 * where] = a
            if len(set(addresses + [b])) != 17 or len(set(table)) != 16:
                raise ValueError("Invalid episode")
            trials_out.append([*addresses, b, where, k, t % 2, random.integers(6)])
    return np.array(trials_out, dtype=np.int64)


def collect(plan):
    if MANIFEST.exists() or FILE.exists():
        raise FileExistsError(MANIFEST)
    if not plan or sha(PLAN) != plan or sha(OUTPUT / "nccu_check.json") != CHECK:
        raise ValueError("expected registration")
    cv2.setNumThreads(1)
    start = time.monotonic()
    rec = read(OUTPUT / "nccu_check.json")
    if rec["source"] != SOURCE:
        raise ValueError("audit")
    data, x = enroll(SOURCE)
    a, b, c = (data[s] for s in FOLDS)
    forbidden = {r["mask"] for r in b + c}
    rehearsal, _ = omni("fit")
    checks, _ = omni("dev")
    conflicts = Counter()
    masks = defaultdict(list)
    for i, z in enumerate(rehearsal.numpy()):
        masks[same(z)].append((0, i // 20, i))
    for i, r in enumerate(a):
        masks[r["mask"]].append((1, r["label"], i))
    omni_check = {same(z) for z in checks.numpy()}
    exclude = forbidden | omni_check
    labels = {}
    X = []
    profiles = []
    for k, obs in masks.items():
        if k in exclude:
            conflicts["dev_or_test_mask"] += len(obs)
            continue
        if len({(s, label) for s, label, j in obs}) != 1:
            conflicts["ambiguous"] += len(obs)
            continue
        source, label, ordinal = obs[0]
        conflicts["dupe"] += len(obs) - 1
        gid = labels.setdefault((source, label), len(labels))
        profiles.append(gid)
        X.append(x[a[ordinal]["index"]] if source else rehearsal[ordinal].numpy())
    partition = sum(1 for key in labels if key[0] == 0)
    if any((key[0] == 0) != (j < partition) for key, j in labels.items()) or partition < 128:
        raise ValueError("expected ordered background then cursive")
    dev = lookup_tables(b, 724022)
    test = lookup_tables(c, 724023)
    marks = np.stack(X)
    held = forbidden & {same(z) for z in rehearsal.numpy()}
    if any(same(z) in exclude for z in marks):
        raise ValueError("held practice mask")
    y = np.asarray(profiles, dtype=np.int64)
    np.savez(FILE, train=marks, labels=y, development=dev)
    req = dict(
        plan=plan,
        sources=SOURCE,
        background=PIN,
        reader=STROKE,
        bindings=pins(),
        bank=sha(FILE),
        train=same(marks),
        rehearsal_rows=int((y < partition).sum()),
        rows=len(marks),
        classes=len(labels),
        partition=partition,
        singles=sum(v == 1 for v in Counter(profiles).values()),
        exclusions=conflicts,
        rehearsal_already_seen=len(held),
        test_schedule=same(test),
        dev_schedule=same(dev),
        dev_n=len(dev),
        test_n=len(test),
        seconds=time.monotonic() - start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write(MANIFEST, req)
    print("prepared", sha(MANIFEST), len(marks), len(labels), len(held), len(test), flush=True)


def assets(pin):
    if not pin or sha(MANIFEST) != pin:
        raise ValueError("Expected practice materials")
    h = read(MANIFEST)
    if sha(FILE) != h["bank"] or h["bindings"] != pins():
        raise ValueError("Practice source drift")
    with np.load(FILE, allow_pickle=False) as d:
        x, y, t = d["train"], d["labels"], d["development"]
    if same(x) != h["train"] or same(t) != h["dev_schedule"]:
        raise ValueError("Recording drift")
    return h, x, y, t


if __name__ == "__main__":
    collect(*sys.argv[1:])
