"""Freeze the impression training frequencies and the remaining paragraphs before fitting."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter
import numpy as np
from safetensors import safe_open

from research import train_stream_impressions as base, score_stream_page_overlap as earlier
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

old = base.reserve
scan = earlier.scan
PUB = base.PUB / "short"
DIR = base.HOME / "short"
OUT = PUB / "sources.json"
TABLE = DIR / "frequencies.u64"
PRIOR = "87904df9e7125aa780c67b72cfe16d60cd6ed55de8fd062eb21cdf24ef0454ef"
RULE = "3e996d1a47b95730df5b2ca7b9f2186881be59e03e5bdc12bbfd48bd67b1a9b3"
CACHE = "7f4ca9ec2c4106a6a8aa0b7408bbed4093ac7469dba3e8c78827d73a25e9c956"
COUNT = 2048
START = 10_000
CODE = (
    "research/reserve_stream_frequency_code.py",
    base.HERE,
    old.HERE,
    "research/score_stream_page_overlap.py",
    "research/screen_stream_shaped.py",
    "research/reserve_stream_shaped.py",
)


def bind(pin):
    if not __debug__ or pin != RULE or sha(PUB / "design.md") != pin:
        raise ValueError("Check registration")
    if sha(base.PUB / "result.json") != PRIOR or sha(scan.RECEIPT) != earlier.REPORT:
        raise ValueError("Changed prior comparison")
    if sha(old.RESULT) != base.SOURCE or sha(base.RECORD) != CACHE:
        raise ValueError("Prior preparation mismatch")
    meta = read(old.RESULT)
    assert meta["bindings"] == old.bind(old.RULE) and meta["witness"] == sha(old.WITNESS)
    info = read(scan.RECEIPT)
    assert info["bindings"] == scan.authorize(scan.SIGNED) and sha(scan.CLOSED) == info["witnesses"]
    return dict(
        rule=pin,
        prior=PRIOR,
        sources=base.SOURCE,
        cache=CACHE,
        bilingual=earlier.REPORT,
        keys=sha(base.core.MATERIAL / "typed.safetensors"),
        code={p: sha(p) for p in CODE},
    )


def labels():
    desc = base.archive(CACHE, False)
    path = base.DIRECTORY / "labels.bin"
    assert sha(path) == desc["files"][path.name]["sha256"]
    raw = np.memmap(path, mode="r", dtype="<u2", shape=(base.STEPS, base.SITES))
    hist = np.zeros(base.SKIP + 1, dtype="<u8")
    for block in np.array_split(raw, 64):
        hist += np.bincount(block.ravel(), minlength=len(hist)).astype("<u8")
    assert not hist[base.SIZE : -1].any()
    assert int(hist[-1]) == desc["archive"]["structural"]
    assert int(hist[: base.SIZE].sum()) == desc["archive"]["hidden"] + desc["archive"]["visible"]
    return hist[: base.SIZE]


def assignments(hist):
    if len(hist) != base.SIZE:
        raise ValueError("Incomplete impression classes")
    frequent = np.lexsort((np.arange(len(hist)), -hist.astype(np.int64)))[:COUNT]
    random = np.random.Generator(np.random.PCG64(8123313)).choice(len(hist), COUNT, replace=False)
    return dict(frequent=frequent.tolist(), random=random.tolist(), shared=[])


def runs(x):
    filtered = "".join(map(chr, scan.panel.retained(x)))
    return len(filtered), {filtered[j : j + scan.WIDTH] for j in range(len(filtered) - scan.WIDTH + 1)}


def materials():
    report = read(old.RESULT)
    original = read(old.WITNESS)
    taken = {s["index"] for s in report["rows"]}
    codec, _ = old.pages.lexicon()
    dev = old.prior.Pages(codec, "dev")
    seen = set()
    pool = []
    for i, (r, bad) in enumerate(zip(original["candidates"], original["excluded"], strict=True)):
        assert i == r["index"] < START
        if bad:
            continue
        s = old.paragraph(dev, old.pages.GROUPS.index(r["collection"]), r["window"])
        assert len(s) == r["cells"] and r["holes"] == old.intervals(s, r["rank"])
        assert r["passage"] == sha256(s.encode()).hexdigest()
        n, z = runs(s)
        assert n >= 96 and seen.isdisjoint(z)
        seen.update(z)
        if i not in taken:
            pool.append((r, s))
    assert len(pool) == 259 and len(taken) == 746
    counts = Counter()
    records = scan.panel.prior.inputs(scan.panel.LENS)
    flags = read(scan.CLOSED)["flags"][-513:]
    assert len(records) == len(flags) == 513 and sum(flags) == 41
    assert scan.cohort(records, flags) == read(scan.RECEIPT)["earlier"]
    with safe_open(base.core.MATERIAL / "typed.safetensors", framework="pt", device="cpu") as f:
        allowed = set(f.get_tensor("keys").tolist())
    assert all(all(ord(c) in allowed for c in s) for _, s in pool)
    for j, (item, bad) in enumerate(zip(records, flags, strict=True)):
        txt = item["context"][:384]
        n, words = runs(txt)
        rank = sha256(f"short/8123314/{j}".encode()).hexdigest()
        label = "mlqa-" + item["language"]
        if bad:
            code = "earlier_overlap"
        elif len(txt) < 160 or n < 96:
            code = "length"
        elif not (gaps := old.intervals(txt, rank)):
            code = "placement"
        elif any(ord(c) not in allowed for c in txt):
            code = "unavailable_input"
        elif not seen.isdisjoint(words):
            code = "panel_overlap"
        else:
            seen.update(words)
            r = dict(
                index=START + j,
                collection=label,
                window=j,
                rank=rank,
                cells=len(txt),
                holes=gaps,
                passage=sha256(txt.encode()).hexdigest(),
            )
            pool.append((r, txt))
            code = "admitted"
        counts[label + "/" + code] += 1
    assert sum(counts.values()) == 513
    return pool, counts


def signed(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Missing material pin")
    data = read(OUT)
    assert bind(RULE) == data["bindings"] and sha(TABLE) == data["histogram"]
    hist = np.fromfile(TABLE, dtype="<u8")
    assert assignments(hist) == data["assigned"]
    return data


def panel(pin):
    data = signed(pin)
    examples, counts = materials()
    assert data["rows"] == [r for r, _ in examples] and counts == data["decisions"]
    return examples


def main(pin):
    t = perf_counter()
    cg = cpu()
    b = bind(pin)
    if OUT.exists() or TABLE.exists():
        raise FileExistsError("Keep material and selection")
    hist = labels()
    selected = assignments(hist)
    examples, counts = materials()
    rows = [r for r, s in examples]
    assert len({r["index"] for r in rows}) == len(examples)
    counts_by_source = Counter(r["collection"] for r in rows)
    recap = {k: dict(rows=len(v), exposures=int(hist[v].sum())) for k, v in selected.items()}
    assert b == bind(pin)
    stats = receipt(cg, t)
    assert not stats["swap_bytes"] and stats["seconds"] <= 2700
    DIR.mkdir(parents=True, exist_ok=True)
    hist.tofile(TABLE)
    write(
        OUT,
        dict(
            bindings=b,
            assigned=selected,
            allocation=recap,
            histogram=sha(TABLE),
            decisions=counts,
            training=int(hist.sum()),
            row_count=len(rows),
            counts=counts_by_source,
            rows=rows,
            cost=stats,
        ),
    )
    print(sha(OUT), recap, counts_by_source, stats, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
