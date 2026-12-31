"""Exclude hits in supervised passages and the earlier unsupervised course."""

from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter
import numpy as np
from research.reading_confirmation import exposure as exp
from research.reading_confirmation.exposure import old, read
from research.two_questions import reserve as tw
from research.two_questions.reserve import census, overlap, build
from . import study as s
from .study import c

PRIVATE = "exposure.json"


def extra(docs):
    census_doc = census.s.read("census", tw.s.CENSUS)
    courses = {}
    courses["coqa"] = overlap(
        docs, (item["story"] for item in census.s.rows(census_doc, census.FIT))
    )
    before = tw.old.read("course", tw.s.COURSE)
    items, counts = build.filtered()
    assert counts == before["unavailable"]
    train = items["train"]
    ids = sha256()
    for r in train:
        ids.update(r["id"].encode())
    assert ids.hexdigest() == before["source_order"]["train"] and len(train) == 162549
    courses["joint"] = overlap(docs, (r["passage"] for r in train))
    del items, train
    trace = {}
    keep = np.ones(len(docs), dtype=bool)
    for key, (n, whole, shared) in courses.items():
        keep[list(whole | shared)] = False
        trace[key] = dict(
            n=n, whole=len(whole), shared=len(shared), hits=len(whole | shared)
        )
    print("supervised", trace, flush=True)
    return keep, trace


def pretrain(x):
    info = old.pages.authenticated(old.ARCHIVE)
    assert exp.bind(s.FIRST)["mask"] == info["bindings"][str(old.pages.DROPPED)]
    omitted = read(old.pages.DROPPED)
    codec, _ = old.pages.lexicon()
    pools = old.pages.reader(codec, "fit")
    text = [s["passage"] for s in x]
    n = len(text)
    text += old.probes(codec, pools, omitted)
    search = old.Screen(text)
    groups = {}
    witness = {}
    hit = np.zeros(n, dtype=bool)
    for j, name in enumerate(old.pages.GROUPS):
        start = perf_counter()
        stat, hits = search.run(pools, j, omitted[name])
        ref = info["fit"]["groups"][name]
        assert hits[n + j, 0] > 0 and all(
            stat[key] == ref[key] for key in ("records", "glyphs")
        )
        address = search.confirm(codec, pools.inputs[j], hits, text)
        assert len(address) == int((hits[:, 0] > 0).sum())
        witness[name] = address
        matched = hits[:n, 0] > 0
        hit |= matched
        groups[name] = dict(
            **stat,
            elapsed=perf_counter() - start,
            positive_probe=True,
            matched=int(matched.sum()),
            verified=len(address),
        )
        print(name, int(matched.sum()), round(groups[name]["elapsed"], 1), flush=True)
    totals = {k: sum(m[k] for m in groups.values()) for k in old.FIELDS}
    assert totals["records"] == 9258002 and totals["glyphs"] == 14692328578
    return hit, witness, groups, totals


def subset(rows, flags):
    return Counter(r["key"] for r, flag in zip(rows, flags, strict=True) if flag)


def main(pin):
    t, b = s.next_stage(
        "screen",
        "roster",
        pin,
        s.ROOT / "screen.py",
        s.CP / "exposure.py",
        "research/two_questions/reserve.py",
        "research/screen_stream_shaped.py",
        "research/reading_windows/build.py",
        "research/turn_memory/census.py",
    )
    roster = s.read("roster", pin)
    x = list(c.consume(s.WORK / s.WORDS, roster["questions"]))
    keep, lessons = extra(x)
    hit, witness, groups, totals = pretrain(x)
    good = (keep & ~hit).tolist()
    info = dict(
        take=good, supervised=keep.tolist(), pretrain=hit.tolist(), witnesses=witness
    )
    s.end(
        "screen",
        t,
        b,
        source=pin,
        pretrain=groups,
        totals=totals,
        supervision=lessons,
        admit=subset(x, good),
        opposed=subset(x, ~keep),
        prefix=subset(x, hit),
        evidence=c.save(s.WORK / PRIVATE, info),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
