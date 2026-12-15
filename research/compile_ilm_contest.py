"""Build two matched lessons with real illustrations, with and without competing marks."""

from collections import Counter
from itertools import groupby
from time import perf_counter
import sys
import numpy as np
from radial.ilm.competition import render

from research import prepare_stream_swaps as core
from research.ilm_biography_data import check, read, write, sha
from research.emit_stream_inline import cpu, receipt

PUBLIC = core.src.PUBLIC / "contest"
PRIVATE = core.src.PRIVATE / "contest"
PLAN = PUBLIC / "design.md"
REPORT = PUBLIC / "schedule.json"
STORE = PRIVATE / "compiled"
FILES = ["menu.npy", "cells", "layout"]
BIND = ["radial/ilm/competition.py", *core.BIND, core.src.SCRIPT, "research/compile_ilm_contest.py"]
ARMS = ("two", "four")
SEED = 606342
STEPS = core.STEPS


def white_runs(p, blank):
    for is_printed, group in groupby(range(len(p)), key=lambda i: p[i] not in blank):
        if is_printed:
            sites = list(group)
            yield sites[0], len(sites)


def separate(a, b, gap=0):
    i, n = a
    j, m = b
    return i + n + gap <= j or j + m + gap <= i


def outside(lang, q, u, p, targets, blank, rng):
    """Uniform among the first nonempty stratum. Only one row of a paragraph per sample."""
    singles = [(k, 1) for k, w in enumerate(p) if w not in blank]
    words = list(white_runs(p, blank)) if lang == 0 else singles
    known = set(q + u)

    def unmentioned(site):
        i, n = site
        if p[i] not in known:
            return True
        word = p[i : i + n]
        return n > 1 and all(not core.src.contains(text, word) for text in (q, u))

    safe = [s for s in words if all(separate(s, t, 1) for t in targets)]
    fresh = [s for s in safe if unmentioned(s)]
    for name, pool in [
        ("novel", fresh),
        ("shared", safe),
        ("cells", [s for s in singles if all(separate(s, t) for t in targets)]),
    ]:
        if len(pool) >= 2:
            i, j = map(int, rng.choice(len(pool), 2, replace=False))
            return [pool[i], pool[j]], name
    raise ValueError("Need two competing sites")


def main(pin, original):
    tick = perf_counter()
    root = cpu()
    check(__debug__ and sha(PLAN) == pin and not REPORT.exists(), "plan")
    old = core.verify(original)
    source = core.src.verify(old["source"])
    banks, raw = core.src.stores()
    roster = np.load(core.src.PAIRS, allow_pickle=False)
    en = source["paragraphs"]["en"]
    bank = np.load(core.STORE / "bank.npy", allow_pickle=False)
    selected = np.load(core.src.PALETTE, allow_pickle=False)
    start = sum(map(len, banks))
    check(
        start + len(selected) == len(bank) and np.array_equal(bank[:start], np.concatenate(banks, 0)),
        "bank",
    )
    blank = set(np.flatnonzero(~bank.any(1)).tolist())
    _, order, codes = core.schedule(len(roster), en, len(selected))
    first = np.load(core.STORE / "lessons.npy", allow_pickle=False)
    check(np.array_equal(np.column_stack([order, codes.reshape(STEPS, -1)]), first), "match")
    rng = np.random.default_rng(SEED)
    pairs = np.empty((STEPS, 2, 4, 4, 5), "<i4")
    counts = Counter()
    STORE.mkdir(parents=True, exist_ok=False)
    with (STORE / "cells").open("xb") as cells, (STORE / "layout").open("xb") as layout:
        book = core.Sheets(cells, layout)
        for s, batch in enumerate(order):
            for slot, row in enumerate(batch):
                corpus, x, y = map(int, roster[row])
                lang = slot // 2
                check(lang == int(corpus > 0), "corpus")
                q, u, p, i, n, j, m = core.src.packet(
                    *(core.recover(raw[lang], k, lang * len(banks[0])) for k in (x, y))
                )
                targets = [(i, n), (j, m)]
                counts[core.src.TASKS[corpus]] += 1
                if slot % 2 == 0:
                    pairs[s, :, slot] = book.push(q, u, p, p, *targets)
                    continue
                extra, kind = outside(lang, q, u, p, targets, blank, rng)
                counts[f"{lang}/{kind}"] += 1
                ids = (codes[s, lang] + start).tolist()
                while len(ids) < 4:
                    add = int(rng.integers(start, len(bank)))
                    if add not in ids:
                        ids.append(add)
                check(not (set(ids) & (blank | set(q + u))), "unassigned pictures")
                pairs[s, 0, slot] = book.push(q, u, *render(p, targets, [], ids[:2]))
                pairs[s, 1, slot] = book.push(q, u, *render(p, targets, extra, ids))
            if (s + 1) % 1024 == 0:
                print(s + 1, book.offset, flush=True)
    check(
        (STORE / "cells").stat().st_size == book.offset * 8
        and (STORE / "layout").stat().st_size == book.offset * 18,
        "size",
    )
    check(
        np.array_equal(pairs[:, 0, ::2], pairs[:, 1, ::2]) and (pairs[:, :, 1::2, :, 3] % 96 == 0).all(),
        "label scopes",
    )
    np.save(STORE / "menu.npy", pairs, allow_pickle=False)
    report = dict(
        plan=pin,
        original=original,
        code={f: sha(f) for f in BIND},
        files={f: sha(STORE / f) for f in FILES},
        seed=SEED,
        steps=STEPS,
        packets=dict(counts),
        cells=book.offset,
        samples=int(pairs[:, 0, :, :, :1].size),
        positions=pairs[..., :2].sum(axis=(0, 2, 3, 4)).tolist(),
        padded=STEPS * 16 * 960,
        cost=receipt(root, tick),
    )
    write(REPORT, report)
    print(sha(REPORT), counts, report["cost"])


def verify(pin):
    check(__debug__ and sha(REPORT) == pin, "registration")
    doc = read(REPORT)
    core.verify(doc["original"])
    check(
        doc["steps"] == STEPS and doc["plan"] == sha(PLAN) and doc["code"] == {f: sha(f) for f in BIND},
        "source",
    )
    check(doc["files"] == {f: sha(STORE / f) for f in FILES}, "assets")
    return doc


if __name__ == "__main__":
    main(*sys.argv[1:])
