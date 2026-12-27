"""Seal the Chinese training and measurement partitions independently of new logits.

The development input carries no annotation. Only the final grader joins it.
"""

import sys
from collections import Counter, defaultdict
from research.ink_span import panels
from research.whole_intervals import reserve as prior
from research.whole_intervals.reserve import count, chunks, old
from . import study as n
from .study import w, s, c


def authentic(split):
    name = split + (".sources.gz" if split == "dev" else ".rows.gz")
    h = c.read(n.OLD, n.PIN)["private"][name]
    rows = [r for r in c.consume(n.BANK / name, h) if r["language"] == "zh"]
    assert len(rows) == dict(train=2470, calibration=277, dev=1047)[split]
    assert len(set(r["id"] for r in rows)) == len(rows)
    return rows


def eligible(row, guard):
    p, q = row["passage"], row["question"]
    if not 1 <= count(q) <= 128 or not count(p) or count(p) + count(q) > 509:
        return "length"
    if guard.rejects(dict(p=p, key=row["id"], group=row["group"])) or guard.overlaps(q):
        return "guard"
    return None


def match_earlier(fit, evals):
    # Store the smaller side only. Require literal equality after the original
    # normalizer, even for hashes that collide.
    x = set(old.normal(r["passage"]) for r in evals)
    q = set(old.normal(r["question"]) for r in evals)
    z = set(h for p in x for h in chunks(p))
    oldctx = set()
    oldq = set()
    oldchunks = set()
    seen = set()
    for r in fit:
        v = old.normal(r["q"])
        if v in q:
            oldq.add(v)
        if r["p"] in seen:
            continue
        seen.add(r["p"])
        p = old.normal(r["p"])
        if p in x:
            oldctx.add(p)
        oldchunks.update(z.intersection(chunks(p)))

    def reason(row):
        if old.normal(row["question"]) in oldq:
            return "question_shared"
        p = old.normal(row["passage"])
        if p in oldctx:
            return "passage_shared"
        if not oldchunks.isdisjoint(chunks(p)):
            return "window_shared"
        return None

    return reason


def train(row):
    p = row["passage"]
    assert (not row["sites"]) == row["absent"]
    if row["absent"]:
        # This address is used only to construct the crop geometry. The
        # optimizer never sees a fabricated answer event on a negative.
        i = next(i for i, x in enumerate(p) if not x.isspace())
        j = i + 1
    else:
        locs = [
            (a, b)
            for a, b in row["sites"]
            if 0 <= a < b <= len(p) and 0 < count(p[a:b]) <= 128
        ]
        if not locs:
            return
        i, j = locs[0]
    return dict(
        p=p,
        q=row["question"],
        id=row["id"],
        group=row["group"],
        views=[0, 1],
        source="absent" if row["absent"] else "present",
        absent=row["absent"],
        primary={"left": i, "right": j, "text": p[i:j]},
        photo=None,
        accepted=["same"],
    )


def main(pin):
    t, b = n.begin(
        "roster",
        n.R / "reserve.py",
        old.GATE,
        "research/novel_pages/reserve.py",
        w.path("roster"),
        w.R / "reserve.py",
        s.file("panels"),
        s.R / "panels.py",
    )
    m = w.read("roster", pin)
    held = list(c.consume(panels.ORDER, s.load("panels", w.SPLIT[0])["record"]))
    assert len(held) == 275
    qs, shared = prior.rejector(held)
    gate = old.guard()
    rows = {}
    tally = defaultdict(Counter)
    for split in ("train", "calibration", "dev"):
        rows[split] = []
        for r in authentic(split):
            fail = eligible(r, gate)
            if split == "train":
                if old.normal(r["question"]) in qs:
                    fail = fail or "question_shared"
                if shared(r["passage"]):
                    fail = fail or "passage_shared"
                if not fail:
                    r = train(r)
                    if not r:
                        fail = "no_location"
            if fail:
                tally[split][fail] += 1
            else:
                rows[split].append(r)
    earlier = list(c.consume(prior.FILE, m["files"][prior.FILE.name]))
    assert len(earlier) == m["count"]
    evals = rows["calibration"] + rows["dev"]
    reason = match_earlier(earlier, evals)
    recent = match_earlier(rows["train"], evals)
    files = {}
    totals = {}
    for split, path in zip(
        ("train", "calibration", "dev"), (n.TRAIN, n.CAL, n.DEV), strict=True
    ):
        d = tally[split]
        kept = []
        for r in rows[split]:
            if split != "train":
                fail = reason(r)
                if fail:
                    d["previous_" + fail] += 1
                    continue
                fail = recent(r)
                if fail:
                    d["new_" + fail] += 1
                    continue
                assert ("absent" in r) == (split != "dev")
            kept.append(r)
            d["admitted"] += 1
        files[path.name] = c.rows(path, kept)
        assert list(c.consume(path, files[path.name])) == kept
        assert sum(d.values()) == dict(train=2470, calibration=277, dev=1047)[split]
        totals[split] = dict(
            requests=len(kept), groups=len(set(r["group"] for r in kept))
        )
        if split != "dev":
            totals[split].update(
                absent=sum(r["absent"] for r in kept),
                present=sum(not r["absent"] for r in kept),
            )
    qualified = (
        min(totals["calibration"][x] for x in ("absent", "present")) >= 64
        and totals["dev"]["requests"] >= 400
    )
    print(dict(tally), totals, qualified, flush=True)
    n.emit(
        "roster",
        t,
        b,
        files=files,
        whole_roster=pin,
        counts=totals,
        exclusions=dict(tally),
        qualified=qualified,
        history=n.PIN,
        prior_training_requests=len(earlier),
        development_annotations=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
