"""Exclude verified course matches before fixing a new paired document roster."""

from collections import Counter
import sys
from time import perf_counter

import numpy as np

from research import screen_stream_shaped as old
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from . import reserve as r


PUBLIC = r.PUBLIC / "exposure.json"
PRIVATE = r.PRIVATE / "exposure.json"


def bind(pin):
    if sha(r.OUT) != pin or not __debug__:
        raise ValueError("Supply the complete enrolled set")
    if old.WIDTH != 47 or sha(old.pages.SOURCE) != old.ARCHIVE:
        raise ValueError("Expected original pretraining release")
    return dict(
        pages=pin,
        training=old.ARCHIVE,
        model_independent=True,
        mask=sha(old.pages.DROPPED),
        code={
            str(p): sha(p)
            for p in (
                *old.BOUND,
                "research/reserve_stream_shaped.py",
                "research/evidence_geometry/exposure.py",
            )
        },
    )


def verify(pin, source):
    if sha(PUBLIC) != pin or not __debug__:
        raise ValueError("Supply the external score-free exposure receipt")
    item = read(PUBLIC)
    assert item["bindings"] == bind(source) and item["witnesses"] == sha(PRIVATE)
    x = r.inputs(source)
    y = read(PRIVATE)
    flags = y["flags"]
    seen = set()
    for by_source in y["witnesses"].values():
        seen.update(int(k) for k in by_source if int(k) < len(x))
    assert flags == [i in seen for i in range(len(x))]
    selected, summary = choose(x, flags)
    assert [d["id"] for d in selected] == item["addresses"] and item["collections"] == summary
    assert item["bilingual"] == all(summary[k]["kept"] >= r.MIN[k] for k in r.BILINGUAL)
    assert item["qualified"] == all(summary[k]["kept"] >= r.MIN[k] for k in r.CORE)
    return selected


def choose(x, flags):
    by_key = {k: Counter(source=0, pretraining=0, short=0, surplus=0, kept=0) for k in r.NAMES}
    keep = []
    for row, seen in zip(x, flags, strict=True):
        c = by_key[row["key"]]
        c["source"] += 1
        if len(old.panel.retained(row["passage"])) < old.WIDTH:
            c["short"] += 1
        elif seen:
            c["pretraining"] += 1
        elif c["kept"] >= r.KEEP[row["key"]]:
            c["surplus"] += 1
        else:
            keep.append(row)
            c["kept"] += 1
    assert all(sum(v for k, v in c.items() if k != "source") == c["source"] for c in by_key.values())
    return keep, by_key


def main(pin):
    if PUBLIC.exists() or PRIVATE.exists():
        raise ValueError("Preserve the pretraining screen")
    root = cpu()
    t = perf_counter()
    b = bind(pin)
    x = r.inputs(pin)
    info = old.pages.authenticated(old.ARCHIVE)
    assert b["mask"] == info["bindings"][str(old.pages.DROPPED)]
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
        assert hits[n + j, 0] > 0 and all(stat[key] == ref[key] for key in ("records", "glyphs"))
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
    write(PRIVATE, dict(flags=hit.tolist(), witnesses=witness))
    selected, collections = choose(x, hit.tolist())
    write(
        PUBLIC,
        dict(
            bindings=b,
            groups=groups,
            totals=totals,
            collections=collections,
            addresses=[d["id"] for d in selected],
            bilingual=all(collections[k]["kept"] >= r.MIN[k] for k in r.BILINGUAL),
            qualified=all(collections[k]["kept"] >= r.MIN[k] for k in r.CORE),
            exploratory=collections["de-writing"]["kept"] >= r.MIN["de-writing"],
            binary=search.code,
            training_table=old.sha256_bytes(pools.table),
            mapping=old.sha256_bytes(search.keep),
            witnesses=sha(PRIVATE),
            cost=receipt(root, t),
        ),
    )
    assert verify(sha(PUBLIC), pin) == selected
    print("screened", collections, sha(PUBLIC), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
