"""Screen enrolled pages on all 13 visual pretraining sources. Does not change enrollment."""

from collections import Counter
import sys
from time import perf_counter

import numpy as np

from research import screen_stream_shaped as old
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from . import reserve as r


ENROLLMENT = "7bf937095d6f9520817ce55997aa9a28ed3a8b2a5a2dfd135cd623a4eacf3a16"
PUBLIC = r.PUBLIC / "exposure.json"
PRIVATE = r.PRIVATE / "exposure.json"


def bind(pin):
    if pin != ENROLLMENT or sha(r.OUT) != pin or not __debug__:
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
                "research/visual_reading/exposure.py",
            )
        },
    )


def verify(pin):
    if sha(PUBLIC) != pin or not __debug__:
        raise ValueError("Supply the external score-free exposure receipt")
    item = read(PUBLIC)
    assert item["bindings"] == bind(ENROLLMENT) and item["witnesses"] == sha(PRIVATE)
    x = r.inputs(ENROLLMENT)
    y = read(PRIVATE)
    flags = y["flags"]
    seen = set()
    for by_source in y["witnesses"].values():
        seen.update(int(k) for k in by_source if int(k) < len(x))
    assert flags == [i in seen for i in range(len(x))]
    return {s["id"]: flag for s, flag in zip(x, flags, strict=True)}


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
    short = Counter(s["key"] for s in x if len(old.panel.retained(s["passage"])) < old.WIDTH)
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
    collections = {}
    for name in r.NAMES:
        selected = hit[[d["key"] == name for d in x]]
        collections[name] = dict(
            n=len(selected),
            hits=int(selected.sum()),
            short=short[name],
            remaining=int((~selected).sum()),
        )
    write(
        PUBLIC,
        dict(
            bindings=b,
            groups=groups,
            totals=totals,
            collections=collections,
            binary=search.code,
            training_table=old.sha256_bytes(pools.table),
            mapping=old.sha256_bytes(search.keep),
            witnesses=sha(PRIVATE),
            cost=receipt(root, t),
        ),
    )
    assert sum(verify(sha(PUBLIC)).values()) == hit.sum()
    print("screened", collections, sha(PUBLIC), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
