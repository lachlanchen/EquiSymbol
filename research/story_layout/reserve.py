"""Recover all whitespace exclusions. Never read the earlier answer ledgers."""

from collections import Counter
from zipfile import ZipFile
import sys
from research.grid_crossing import reserve as first
from . import printer, study as s
from .study import c

INPUTS, GOLD, IMAGES = first.INPUTS, first.GOLD, first.IMAGES
KEY, RAW = first.KEY, first.RAW
seen, src = first.seen, first.src


def rejected(text, face):
    return tuple(sorted({ord(ch) for ch in text if face.stamp(ch) is None}))


def inputs(report):
    records = list(s.rows(report, INPUTS))
    assert len(records) == report["selected"]
    assert [r["ordinal"] for r in records] == list(range(len(records)))
    assert len({seen.norm(r["passage"]) for r in records}) == len(records)
    assert [r["donor"] for r in records] == [
        r["ordinal"] for r in records[1:] + records[:1]
    ]
    assert all(r["id"] == src.uid(KEY, r["passage"]) for r in records)
    return records


def media(report, records, rebuild=False):
    with ZipFile(s.file(report, IMAGES)) as z:
        result = {}
        for r in records:
            for face in printer.VIEWS:
                key = r["media"][face]
                blob = z.read(key)
                if c.digest(blob) != key or (
                    rebuild
                    and printer.paint(r["passage"], face) != (blob, r["stats"][face])
                ):
                    raise ValueError("A page failed verification")
                result[r["ordinal"], face] = blob
        assert len(z.infolist()) == len({c.digest(v) for v in result.values()})
    return result


def bindings():
    return [
        s.R / "reserve.py",
        s.R / "printer.py",
        *first.bindings(),
        c.check(first.s.path("source"), s.ROSTER),
    ]


def select():
    earlier = first.inputs(first.s.read("source", s.ROSTER))
    rows = first.records()
    assert len(earlier) == 71 and len(rows) == 300
    hits, blocked, history = src.overlap(rows)
    pages = [dict(passage=p) for _, _, p, _ in rows]
    exposure, excluded, prior = first.prior(pages)
    n, x, y = seen.overlap(pages, (p["passage"] for p in earlier))
    exposure["crossing"] = dict(
        contexts=n, exact=len(x), shared=len(y), either=len(x | y)
    )
    exclude = hits | excluded | x | y
    blocked.update(prior)
    blocked.update(seen.norm(q) for pg in earlier for q in pg["questions"])
    face = src.Typesetter("zh")
    counts = Counter(contexts=len(rows), questions=sum(len(q) for _, _, _, q in rows))
    codes = Counter()
    options = []
    for index, (_, _, p, qs) in enumerate(rows):
        missing = rejected(p, face)
        if not missing:
            counts["accepted_printer"] += 1
            continue
        counts["excluded_printer"] += 1
        codes.update(f"U+{c:04X}" for c in missing)
        if not all(chr(c).isspace() for c in missing):
            counts["other_marks"] += 1
            continue
        counts["whitespace_only"] += 1
        if index in exclude:
            counts["prior"] += 1
            continue
        pair = src.choose(p, qs, face, blocked, counts)
        if pair is None:
            counts["no_pair"] += 1
            continue
        options.append((src.uid(KEY, p), p, pair))
    assert (
        counts["excluded_printer"],
        counts["whitespace_only"],
        counts["other_marks"],
    ) == (229, 227, 2)
    unique = {}
    for a in sorted(options, key=lambda row: row[0]):
        unique.setdefault(seen.norm(a[1]), a)
    counts["pair"] = len(options)
    counts["duplicate"] = len(options) - len(unique)
    chosen = list(unique.values())
    assert len(chosen) >= 2 and not (
        {q["id"] for q in earlier} & {a[0] for a in chosen}
    )
    assert all("\n" in p or "\t" in p for _, p, _ in chosen)
    return chosen, dict(counts=counts, codes=codes, history=history, exposure=exposure)


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin("source", *bindings())
    chosen, report = select()
    print("retained", len(chosen), dict(report["counts"]), flush=True)
    pages = []
    targets = []
    used = set()
    stats = {f: Counter() for f in printer.VIEWS}
    with ZipFile(s.W / IMAGES, "x") as z:
        for j, (key, p, (pair, spans)) in enumerate(chosen):
            row = dict(
                key=KEY,
                id=key,
                passage=p,
                questions=[q["question"] for q in pair],
                ordinal=j,
                donor=(j + 1) % len(chosen),
                media={},
                stats={},
            )
            for style in printer.VIEWS:
                png, meta = printer.paint(p, style)
                address = c.digest(png)
                if address not in used:
                    z.writestr(address, png)
                used.add(address)
                row["media"][style] = address
                row["stats"][style] = meta
                stats[style].update(
                    {
                        k: meta.get(k, 0)
                        for k in (
                            "visible",
                            "fallback",
                            "missing",
                            "line_breaks",
                            "wraps",
                            "tabs",
                        )
                    }
                )
            pages.append(row)
            targets.append(
                dict(
                    key=KEY,
                    id=key,
                    ids=[q["id"] for q in pair],
                    targets=[list(map(list, candidates)) for candidates in spans],
                )
            )
    files = {
        IMAGES: c.sha(s.W / IMAGES),
        INPUTS: c.rows(s.W / INPUTS, pages),
        GOLD: c.rows(s.W / GOLD, targets),
    }
    summary = dict(selected=len(pages), files=files)
    assert inputs(summary) == pages and list(s.rows(summary, GOLD)) == targets
    table = media(summary, pages, True)
    assert all(
        table[r["ordinal"], sty] != table[r["donor"], sty]
        for r in pages
        for sty in printer.VIEWS
    )
    s.finish(
        "source",
        t,
        b,
        **summary,
        raw_sha=RAW[2],
        url=RAW[1],
        **report,
        distinct=len(chosen),
        qualified=len(pages) >= 48,
        faces=stats,
    )


if __name__ == "__main__":
    main(sys.argv[1])
