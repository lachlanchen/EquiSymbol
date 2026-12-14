"""Reserve one physical two-question lesson per distinct training paragraph."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from time import perf_counter
import sys
import numpy as np
from research import (
    prepare_stream_parallel as schedule,
    enroll_stream_parallel as data,
    stream_reply_illustrations as art,
)
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write, read

PUBLIC = data.PUBLIC.parent / "swaps"
PRIVATE = data.PRIVATE.parent / "swaps"
DESIGN = PUBLIC / "design.md"
REPORT = PUBLIC / "sources.json"
SCRIPT = "research/reserve_stream_swaps.py"
TASKS = ("squad", "cmrc", "drcd")
PAIRS = PRIVATE / "pairs.npy"
PALETTE = PRIVATE / "pictures.npy"
CACHE = "28fa04b26a6ad2345bcd5f046d276c1900c61b6ae5b2f0236564f483473f4609"
PLAN = "6aaed02360b5b198684f40a52dabeccb6f16ac76cad0b6f3a72edd12076e185d"


def contains(hay, needle):
    return any(hay[n : n + len(needle)] == needle for n, x in enumerate(hay) if x == needle[0])


def packet(a, b):
    q, p, i, n = a
    u, z, j, m = b
    if max(i, j) < min(i + n, j + m):
        return "intersect"
    if len(p) != len(z):
        raise ValueError("Different paragraphs")
    if z != p:
        # No merging, including symbols present only in the second question.
        link = dict(zip(z, p))
        if len(set(link.values())) != len(link) or [link[x] for x in z] != p:
            return "shape"
        converted = [link.get(x, x) for x in u]
        if len(set(z + u)) != len(set(p + converted)):
            return "collision"
        u = converted
    if q == u:
        return "same"
    if any(contains(question, answer) for question in (q, u) for answer in (p[i : i + n], p[j : j + m])):
        return "stated"
    return (q, u, p, i, n, j, m)


def lessons(table, index, labels, groups, blank):
    by = defaultdict(list)
    results = Counter()
    for ix, r in enumerate(table):
        if r["count"] != 1:
            results["multiple_sites"] += 1
            continue
        by[groups[ix]].append(ix)
    results["rows"] = len(table)
    results["paragraphs"] = len(set(groups))
    selected = []
    for group, indices in by.items():
        if len(indices) < 2:
            continue
        pages = {}
        for ix in indices:
            r = table[ix]
            offset, size, q, start = map(int, (r["keys"], r["page"], r["question"], r["start"]))
            seq = index[offset : offset + size + q].tolist()
            i, n = divmod(int(labels[start]), 96)
            assert len(seq) == size + q and 0 <= i <= i + n < size and size + q <= 960
            pages[ix] = (seq[:q], seq[q:], i, n + 1)
        ok = []
        for a, b in combinations(indices, 2):
            trial = packet(pages[a], pages[b])
            results["considered"] += 1
            if isinstance(trial, str):
                results[trial] += 1
                continue
            _, _, p, i, n, j, m = trial
            if (
                sum(x not in blank and not (i <= k < i + n or j <= k < j + m) for k, x in enumerate(p))
                < 2
            ):
                results["no_outside"] += 1
                continue
            ix = int(table[a]["example"])
            jx = int(table[b]["example"])
            key = f'eq-exchange-v1/{int(table[a]["task"])}/{ix}/{jx}'
            ok.append((sha256(key.encode()).digest(), ix, jx))
        results["possible"] += len(ok)
        if ok:
            _, a, b = min(ok)
            selected.append((int(table[indices[0]]["task"]), a, b))
    results["selected"] = len(selected)
    return selected, dict(results)


def stores():
    old = data.material
    old.verify(data.SOURCE)
    schedule.verify(CACHE)
    en, ekeys = old.material.rows()
    zhroot = schedule.STORE
    zh = np.fromfile(zhroot / "roster", schedule.INDEX)
    banks = (
        np.load(old.lens.DIR / "bank.npy", allow_pickle=False)[:, 128:],
        np.load(zhroot / "bank.npy", allow_pickle=False),
    )
    assert all(x.dtype == np.float16 and x.shape[1] == 256 and not x[0].any() for x in banks)
    assert np.array_equal(en["example"], np.arange(len(en)))
    assert np.array_equal(zh["example"], np.arange(len(zh)))
    return banks, (
        (en, ekeys, np.fromfile(old.material.DIR / "positions", "<u4")),
        (zh, np.memmap(zhroot / "index", "<u2", "r"), np.fromfile(zhroot / "positions", "<u4")),
    )


def plate_images():
    info = art.material()
    assert "ink.npy" in info["assets"]
    x = np.load(art.HOME / "ink.npy", allow_pickle=False, mmap_mode="r")
    assert x.shape == (55829, 48, 48) and x.dtype == np.uint8
    return (
        ((x.reshape(-1, 16, 3, 16, 3).sum(axis=(2, 4), dtype="u2") + 4) // 9)
        .reshape(-1, 256)
        .astype("u1")
    )


def unique(ink, banks):
    palette = set()
    for bank in banks:
        pixels = np.rint(bank.astype("f") * 255).astype("u1")
        assert np.array_equal(bank, (pixels.astype("f") / 255).astype("f2"))
        palette.update(map(bytes, pixels))
    counts = Counter(map(bytes, ink))
    good = [i for i, x in enumerate(map(bytes, ink)) if counts[x] == 1 and x not in palette and any(x)]
    report = dict(
        total=len(ink),
        distinct=len(counts),
        printed=sum(x in palette for x in counts),
        repeated=sum(v > 1 for v in counts.values()),
        blank=counts[bytes(256)],
        available=len(good),
    )
    return np.array(good, dtype="<u4"), report


def main(plan, cache):
    t = perf_counter()
    root = cpu()
    if not __debug__ or REPORT.exists() or plan != PLAN or cache != CACHE or sha(DESIGN) != PLAN:
        raise ValueError("Need sealed design and original stores")
    banks, raw = stores()
    print("original printing restored", flush=True)
    ink = plate_images()
    palette, coverage = unique(ink, banks)
    print("illustrations", coverage, flush=True)
    doc = data.closed(schedule.MATERIAL)
    zhtable = raw[1][0][::2]
    chapters = []
    for row, original in zip(data.rows(doc, "training"), zhtable, strict=True):
        assert row["corpus"] == TASKS[int(original["task"])]
        chapters.append(row["passage"])
    chosen = []
    report = {}
    for k, name in enumerate(TASKS):
        lang = int(k > 0)
        table, index, labels = raw[lang]
        if lang:
            table = table[::2]
        keep = table["task"] == k
        keys = (
            [a for a, b in zip(chapters, keep, strict=True) if b]
            if lang
            else table["family"][keep].tolist()
        )
        blank = set(np.flatnonzero(~banks[lang].any(1)).tolist())
        sel, detail = lessons(table[keep], index, labels, keys, blank)
        report[name] = detail
        print(name, detail, flush=True)
        chosen.extend(sel)
    pairs = np.asarray(chosen, dtype="<u4").reshape(-1, 3)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    np.save(PAIRS, pairs, allow_pickle=False)
    np.save(PALETTE, palette, allow_pickle=False)
    en = report["squad"]["selected"]
    zh = len(pairs) - en
    result = dict(
        plan=PLAN,
        script=sha(SCRIPT),
        english=data.SOURCE,
        chinese=CACHE,
        images=art.ORIGINAL,
        corpora=report,
        paragraphs=dict(en=en, zh=zh),
        plates=coverage,
        files={k.name: sha(k) for k in (PAIRS, PALETTE)},
        qualified=min(en, zh, len(palette)) >= 1024,
        cost=receipt(root, t),
    )
    assert result["cost"]["swap_bytes"] == 0
    write(REPORT, result)
    print(sha(REPORT), result["qualified"], result["cost"], flush=True)


def verify(pin):
    if not __debug__ or not pin or sha(REPORT) != pin:
        raise ValueError("Missing source seal")
    doc = read(REPORT)
    assert doc["qualified"] and doc["script"] == sha(SCRIPT) and doc["plan"] == sha(DESIGN) == PLAN
    assert doc["files"] == {k.name: sha(k) for k in (PAIRS, PALETTE)}
    return doc


if __name__ == "__main__":
    main(*sys.argv[1:])
