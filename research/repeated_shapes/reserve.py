"""Reproduce the pressure screen, audit its prefix, then reserve its unused tail."""

from collections import Counter
import sys
import json
from zipfile import ZipFile

from research.ink_pressure import reserve as base
from research.ink_pressure.reserve import (
    PROMPTS,
    GOLD,
    PICTURES,
    KEY,
    paper,
    papers,
    src,
    seen,
    supported,
    pair,
)
from . import study as s
from .study import c


def select(rows, exposed, blocked):
    counts = Counter(rows=len(rows), questions=sum(len(q) for _, _, _, q in rows))
    used = set()
    runs = set()
    blocked = set(blocked)
    out = []
    for i in sorted(range(len(rows)), key=lambda i: src.uid(KEY, rows[i][2])):
        _, doc, text, qs = rows[i]
        digest = seen.norm(text)
        parts = set(seen.phrases(digest))
        if i in exposed:
            counts["previous_page"] += 1
        elif not supported(text):
            counts["passage_print"] += 1
        elif not digest or digest in used or runs & parts:
            counts["duplicate"] += 1
        elif (matched := pair(text, qs, blocked, counts)) is None:
            counts["no_pair"] += 1
        else:
            chosen, targets = matched
            keys = [q["question"] for q in chosen]
            uid = src.uid(KEY, text)
            out.append(
                (
                    dict(key=KEY, id=uid, passage=text, questions=keys),
                    dict(
                        key=KEY,
                        id=uid,
                        external=doc,
                        ids=[q["id"] for q in chosen],
                        targets=targets,
                    ),
                )
            )
            blocked.update(src.old.norm(k) for k in keys)
            runs.update(parts)
            used.add(digest)
    counts["eligible"] = len(out)
    return out, counts


def inputs(report):
    data = list(s.rows(report, PROMPTS))
    assert len(data) == report["selected"]
    assert len({src.old.norm(q) for r in data for q in r["questions"]}) == 2 * len(data)
    assert len({r["id"] for r in data}) == len(data)
    for j, r in enumerate(data):
        assert r["ordinal"] == j and r["donor"] == (j + 1) % len(data)
        assert src.uid(KEY, r["passage"]) == r["id"] and set(r["media"]) == set(
            paper.STYLES
        )
        assert len(r["questions"]) == 2
    return data


def images(report, records, *, check=False):
    found = set()
    with ZipFile(s.file(report, PICTURES)) as z:
        for r in records:
            for style in paper.STYLES:
                hashes = r["media"][style]
                pics = [z.read(a) for a in hashes]
                assert len(pics) == 3 and [c.digest(raw) for raw in pics] == hashes
                if check:
                    assert pics == papers(r, style, None)
                found.update(hashes)
                yield r, style, pics
        assert len(found) == len(z.namelist())


def files():
    return [*base.files(), s.R / "reserve.py"]


def check_prefix(previous, options):
    raw = base.inputs(previous)
    n = len(raw)
    assert (len(options), n) == (190, 128)
    targets = list(s.ph.rows(previous, GOLD))
    for r, g, (p, t) in zip(raw, targets, options[:n], strict=True):
        assert {k: r[k] for k in p} == p
        assert g == json.loads(json.dumps(t))
    assert len({p["id"] for p, _ in options}) == len(options)
    assert len({g["external"] for _, g in options}) == len(options)
    assert len(
        {src.old.norm(q) for p, _ in options for q in p["questions"]}
    ) == 2 * len(options)
    assert len({q for _, g in options for q in g["ids"]}) == 2 * len(options)
    used = {k for p in raw for imgs in p["media"].values() for k in imgs}
    assert len(used) == previous["unique_images"]
    return options[n:], used


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin("population", *files())
    previous = s.ph.read("population", s.PREFIX)
    metadata = paper.material()
    assert previous["fonts"] == metadata
    rows = base.articles("Dev")
    exposed, blocked, census = base.history(rows)
    chosen, counts = select(rows, exposed, blocked)
    assert counts == previous["counts"]
    options, earlier = check_prefix(previous, chosen)
    assert len(options) == 62
    print("Reproduced", len(chosen) - len(options), "new", len(options), flush=True)
    stats = {f: Counter() for f in paper.STYLES}
    unique = set()
    prefix = s.W / PICTURES
    with ZipFile(prefix, "x") as z:
        for i, (row, _) in enumerate(options):
            row.update(ordinal=i, donor=(i + 1) % len(options), media={})
            for face in paper.STYLES:
                keys = []
                for raw_png in papers(row, face, stats[face]):
                    a = c.digest(raw_png)
                    if a not in unique:
                        z.writestr(a, raw_png)
                    unique.add(a)
                    keys.append(a)
                row["media"][face] = keys
    assert unique.isdisjoint(earlier)
    saved = {
        PICTURES: c.sha(prefix),
        PROMPTS: c.rows(s.W / PROMPTS, (p for p, _ in options)),
        GOLD: c.rows(s.W / GOLD, (g for _, g in options)),
    }
    info = dict(files=saved, selected=len(options))
    assert sum(1 for _ in images(info, inputs(info), check=True)) == 2 * len(options)
    s.finish(
        "population",
        t,
        b,
        **info,
        previous=s.PREFIX,
        overlap=dict(ids=0, questions=0, images=0),
        unique_images=len(unique),
        history=census,
        counts=counts,
        fonts=metadata,
        render=stats,
        publisher=base.ORIGINAL,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
