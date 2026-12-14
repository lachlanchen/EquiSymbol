"""Index the aligned training pictures and bind every scheduled English/Chinese update."""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter
from hashlib import sha256
import sys
import numpy as np

from radial.stream_attention_transfer import positions, SIDE
from radial.stream_thumbnail import Thumbnail
from research import enroll_stream_parallel as pairs
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

REPORT = pairs.PUBLIC / "schedule.json"
STORE = pairs.PRIVATE / "indexed"
SEED = 604107
EPOCHS = 4
CHUNK = 64
BATCH = 32
LIMIT = 8
MATERIAL = "49736910de494f51ca14a14351a9869f69b2fa2898baeb9a4ea5f9e5ec68677c"
SCRIPTS = [
    "research/prepare_stream_parallel.py",
    "radial/stream_attention_transfer.py",
    "radial/stream_thumbnail.py",
    "radial/stream_thumbnail.cpp",
    "radial/stream_reading_pixels.py",
    "radial/stream_typebank.py",
    "radial/stream_atlas.py",
    "research/stream_legend.py",
    "research/stream_pointer_batches.py",
]
FILES = ("roster", "positions", "index", "layout", "bank.npy")
INDEX = pairs.old.INDEX


def schedule(sizes, english, cmrc, drcd, seed=SEED):
    """Equal dimensions in all 3 comparisons. Rehearse each old question at most 8 extra times.

    The English and original Chinese batches are the very same rows. Additional
    Chinese slots pair a new article with a similarly sized older question.
    Keep all residual batches. A Chinese id addresses two consecutive rows.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    lessons = []
    epochs = []
    fingerprint = sha256()
    en, zh = sizes
    assert len(cmrc) * LIMIT >= len(drcd)
    for _ in range(EPOCHS):
        buckets = defaultdict(list)
        roll = Counter()

        def put(group, shapes, common, rich):
            size = max(shapes[common], shapes[rich])
            assert 2 <= size <= 960
            buckets[group, (int(size) + CHUNK - 1) // CHUNK * CHUNK].append((int(common), int(rich)))

        for i in english:
            put("en", en, i, i)
        for i in cmrc:
            put("cmrc", zh, i, i)
        # Match within 16-cell bands. Candidate priority is (distance, number
        # of uses, seeded order). Saturated bands disappear for this epoch.
        waiting = defaultdict(list)
        for i in rng.permutation(cmrc):
            waiting[int(zh[i]) // 16].append(int(i))
        available = {k: 0 for k in waiting}
        differences = []
        ordered = rng.permutation(drcd)
        for i in ordered[np.argsort(zh[ordered], kind="stable")]:
            n = int(zh[i])
            # Prefer the least-used band when both centers are equidistant.
            pick = min(
                available, key=lambda k: (abs(16 * k + 7.5 - n), available[k] // len(waiting[k]), k)
            )
            pointer = available[pick]
            seq = waiting[pick]
            j = seq[pointer % len(seq)]
            roll[j] += 1
            if pointer + 1 == LIMIT * len(seq):
                del available[pick]
            else:
                available[pick] += 1
            differences.append(abs(n - int(zh[j])))
            put("new", zh, j, i)
        assert sum(roll.values()) == len(drcd) and max(roll.values()) <= LIMIT
        steps = []
        for (group, t), items in sorted(buckets.items()):
            x = rng.permutation(np.array(items))
            b = BATCH if group == "en" else BATCH // 2
            for j in range(0, len(items), b):
                chunk = x[j : j + b]
                steps.append((group, t, chunk[:, 0].copy(), chunk[:, 1].copy()))
        rng.shuffle(steps)
        stats = Counter()
        for group, t, before, after in steps:
            first = group == "en"
            assert 1 <= len(before) == len(after) <= BATCH // (1 if first else 2)
            n = len(before) * (1 if first else 2)

            def total(ids):
                return int(en[ids].sum() if first else zh[ids].sum() * 2)

            stats.update(steps=1, presentations=n, padded=n * t, replay=total(before), more=total(after))
            stats[group] += n
            fingerprint.update(
                group.encode() + np.asarray([t, len(before), *before, *after], "<u4").tobytes()
            )
        assert stats["presentations"] == len(english) + 2 * (len(cmrc) + len(drcd))
        assert stats["more"] == int(en[english].sum() + 2 * (zh[cmrc].sum() + zh[drcd].sum()))
        assert stats["padded"] >= max(stats["more"], stats["replay"])
        epochs.append(
            dict(
                **stats,
                rehearsed=len(roll),
                maximum=max(roll.values()),
                mean_distance=float(np.mean(differences)),
                p90=float(np.percentile(differences, 90)),
                max_distance=int(max(differences)),
            )
        )
        lessons.extend(steps)
    return lessons, dict(
        sha256=fingerprint.hexdigest(),
        epochs=epochs,
        total={
            k: sum(row[k] for row in epochs)
            for k in ("steps", "presentations", "padded", "replay", "more", "en", "cmrc", "new")
        },
    )


def order(en, zh):
    assert (zh[::2]["question"] == zh[1::2]["question"]).all()
    assert (zh[::2]["page"] == zh[1::2]["page"]).all()
    assert np.array_equal(zh["example"], np.arange(len(zh)))
    enq = np.flatnonzero(en["task"] == 0)
    new = zh[::2]
    base = np.flatnonzero(new["task"] == 1)
    add = np.flatnonzero(new["task"] == 2)
    assert len(enq) == 57820 and len(base) + len(add) == len(new)
    return schedule((en["question"] + en["page"], new["question"] + new["page"]), enq, base, add)


def encode(doc):
    camera = Thumbnail(compiled=True)
    palette = pairs.restore(doc, "training")
    optical = camera(palette)
    # Separate numerical path. The model must see exactly the production thumbnail.
    assert np.array_equal(Thumbnail(compiled=False)(palette), optical)
    bank = np.zeros((len(optical) + 1, 256), dtype="f2")
    bank[1:] = optical.astype("f") / 255
    np.save(STORE / "bank.npy", bank, allow_pickle=False)
    current = 0
    labels = []
    roster = []
    pages = {}
    with (STORE / "index").open("xb") as inv, (STORE / "layout").open("xb") as pos:
        for i, row in enumerate(pairs.rows(doc, "training")):
            sites = row["sites"]
            assert sites == sorted(set(sites))
            q = row["question"]
            t = {"cmrc": 1, "drcd": 2}[row["corpus"]]
            family = pages.setdefault(row["article"], len(pages))
            start = len(labels)
            labels.extend(sites)
            for mode in ("original", "alternate"):
                p = row[mode]
                x = np.array(q + p, dtype="<u2")
                assert 2 <= len(x) <= 960 and 0 < x.min() <= x.max() <= len(palette)
                assert pairs.physical_ok(p, sites)
                roi = positions(x, len(q))
                assert roi.shape == (len(x), SIDE)
                pos.write(roi.tobytes())
                inv.write(x.tobytes())
                roster.append((len(roster), i, family, t, len(q), len(p), current, start, len(sites)))
                current += len(x)
    roster = np.array(roster, dtype=INDEX)
    roster.tofile(STORE / "roster")
    np.asarray(labels, dtype="<u4").tofile(STORE / "positions")
    assert current == doc["training"]["cells"] and len(labels) == doc["training"]["sites"]
    assert len(roster) == 2 * doc["training"]["questions"]
    return roster, dict(
        articles=len(pages),
        cells=current,
        views=len(roster),
        palette=len(palette),
        bitmap=sha256(optical.tobytes()).hexdigest(),
        binary=camera.digest,
    )


def main(pin):
    root = cpu()
    start = perf_counter()
    if pin != MATERIAL or REPORT.exists():
        raise ValueError("Need original inputs")
    doc = pairs.closed(pin)
    pairs.material.verify(pairs.SOURCE)
    STORE.mkdir(parents=True, exist_ok=False)
    roster, spec = encode(doc)
    English, _ = pairs.old.rows()
    _, plan = order(English, roster)
    files = {k: sha(STORE / k) for k in FILES}
    write(
        REPORT,
        dict(
            enrollment=pin,
            archive=pairs.SOURCE,
            seed=SEED,
            code={k: sha(k) for k in SCRIPTS},
            curriculum=plan,
            index=spec,
            files=files,
            cost=receipt(root, start),
        ),
    )
    print("compiled", sha(REPORT), plan["total"], flush=True)


def verify(pin):
    if not __debug__ or not pin or sha(REPORT) != pin:
        raise ValueError("Need original schedule")
    info = read(REPORT)
    assert info["enrollment"] == MATERIAL and info["archive"] == pairs.SOURCE
    assert info["code"] == {k: sha(k) for k in SCRIPTS}
    assert info["files"] == {k: sha(STORE / k) for k in FILES}
    assert info["seed"] == SEED
    return info


if __name__ == "__main__":
    main(*sys.argv[1:])
