"""Independent recount from the actual returned glyphs, boxes and model receipts."""

import sys
from zipfile import ZipFile
import numpy as np
from research.history_inquiry.check import enough
from equisymbol.visual_dialogue import reading

from . import study as t
from .study import c, h, q
from .grade import labels


def correct(row, media, cache):
    if not row["answer"]:
        assert not row["suggestions"]
        return []
    k = row["answer"]["encoded"]
    if k not in cache:
        data = media.read(k + ".eqg")
        assert c.digest(data) == k
        glyphs = reading.opaque(data)
        label = reading.channel(glyphs).spelling()
        if label is None:
            assert len(glyphs) == 1 and reading.lexicon().known(glyphs.cells[0]) == " "
            label = " "
        cache[k] = label
    guesses = [r["text"] for r in row["suggestions"]]
    assert guesses[0] == cache[k] and len(guesses) == len(set(guesses)) <= 5
    return guesses


def verify(summary, data, truth, media, cache, width):
    out = []
    for rec, ref in zip(data, truth, strict=True):
        seq = rec["record"]
        parts = seq["items"][:width]
        found = len(parts) == width and seq["status"] == "ready"
        match = (
            found
            and len(ref["boxes"]) >= width
            and all(
                enough(cell["box"], ref["boxes"][i]) for i, cell in enumerate(parts)
            )
        )
        present = rec["widths"][str(width)]
        flags = []
        for arm in t.METHODS:
            guesses = correct(present["arms"][arm], media, cache)
            ok = guesses[:1] == [ref["head"]]
            flags.append((bool(guesses), ok, match and ok, ref["head"] in guesses))
        out.append((found, match, flags))
    n = len(out)
    assert summary["received"] == sum(i for i, _, _ in out)
    assert summary["located"] == sum(i for _, i, _ in out)
    flags = np.asarray([f for _, _, f in out], dtype=np.int32)
    rng = np.random.default_rng(512217)
    assert [r["sample"]["book"] for r in data] == [
        b for b in h.BOOKS for _ in range(n // 2)
    ]
    half = n // 2
    draws = np.stack(
        [rng.integers(j, j + half, size=(10000, half)) for j in (0, half)], axis=1
    )
    for j, k in enumerate(t.METHODS):
        for record, subset in (
            (summary, flags),
            (summary["books"][h.BOOKS[0]], flags[:half]),
            (summary["books"][h.BOOKS[1]], flags[half:]),
        ):
            nums = record["methods"][k]
            assert [nums[u] for u in ("emitted", "exact", "joint", "top5")] == subset[
                :, j
            ].sum(axis=0).tolist()
        if j:
            changes = summary["contrasts"][k]
            delta = flags[:, 0, 1] - flags[:, j, 1]
            assert changes["gains"] == np.count_nonzero(delta > 0)
            assert changes["losses"] == np.count_nonzero(delta < 0)
            assert changes["difference"] == np.mean(delta)
            interval = np.quantile(delta[draws].sum(axis=(1, 2)) / n, [0.025, 0.975])
            assert np.allclose(changes["interval"], interval, atol=1e-12, rtol=0)
    return bool(
        (flags[:, 0, 2].sum() > half)
        and summary["contrasts"]["exchanged"]["interval"][0] > 0
    )


def main(pin):
    tick, bind = t.begin(
        "check", t.R / "check.py", t.R / "grade.py", q.R / "check.py", t.path("result")
    )
    g = t.read("result", pin)
    w = t.read("write", t.read("seal", g["seal"])["write"])
    f = t.read("fit", w["fit"])
    book = t.read("roster", f["roster"])
    ids = c.read(t.file(book, t.TRAIN))
    with np.load(t.file(f, t.STUDY), allow_pickle=False) as k:
        probs = k["targets"]
        assert probs.min() >= 0 and np.allclose(probs.sum(1), 1, atol=1e-12, rtol=0)
        for i, partner in enumerate(k["shift"]):
            options = [j for j, r in enumerate(ids) if r["book"] == ids[i]["book"]]
            assert partner == options[(options.index(i) + 1) % len(options)] != i
    truth = labels(g["inquiry"])
    source = list(c.consume(t.W / t.MARKS, w["files"][t.MARKS]))
    assert len(source) == len(truth) == 144
    counts = {}
    cache = {}
    with ZipFile(t.file(w, t.MEDIA)) as media:
        for key, sub in (("initial", slice(0, 96)), ("replication", slice(96, None))):
            counts[key] = {}
            for width in (1, 2):
                stats = g["results"][key][str(width)]
                fit = verify(stats, source[sub], truth[sub], media, cache, width)
                assert fit == stats["eligible"]
                counts[key][str(width)] = fit
    goal = all(
        g["results"]["initial"]["2"]["contrasts"][k]["interval"][0] > 0
        for k in ("bank", "uniform", "column", "shuffle")
    )
    assert g["decision"] == dict(
        two_form_gain=goal,
        suggestions={k: all(d[k] for d in counts.values()) for k in ("1", "2")},
    )
    t.publish(
        "check",
        tick,
        bind,
        result=pin,
        verified=True,
        readings=len(cache),
        per_arm=288,
        intervals=24,
        decisions=g["decision"],
        model=f["files"][t.MODEL],
        fit=w["fit"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
