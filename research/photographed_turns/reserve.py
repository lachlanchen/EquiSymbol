"""Reconstitute the old 100 and extend with bare photographed questions."""

import sys
from collections import Counter, defaultdict
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from pathlib import Path

from research.turn_memory import emit as old
from research.turn_memory import census, course
from equisymbol.visual_dialogue import ink
from radial.stream_folio import png
from . import study as s
from .study import c, tm

ROWS = "sources/index.jsonl.gz"
ZIP = "sources/pixels.zip"


def texts(r):
    instruction = census.d.ASK if r["prior"] else ""
    return r["story"], [instruction + q["question"] for q in r["questions"][:4]]


def printout(text, story, turn):
    serif = bool(turn)
    if not text.strip() or not ink.supported(text, serif):
        return None
    damage = 1 + int(c.digest(f"{story}/{turn}")[:4], 16) % 31 if serif else 0
    try:
        return png(ink.snapshot(text, serif=serif, damage=damage))
    except ValueError:
        return None


def rotate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"], r["domain"]].append(r)
    for pool in groups.values():
        assert len(pool) > 1
        for r, x in zip(pool, pool[1:] + pool[:1]):
            assert r["id"] != x["id"] and census.plain(r["story"]) != census.plain(
                x["story"]
            )
            r["donor"] = x["index"]
    return {"/".join(k): len(v) for k, v in sorted(groups.items())}


def roster(memo):
    return list(c.consume(s.W / ROWS, memo["files"][ROWS]))


def inputs(rows, reader, arm):
    def image(key):
        if not key:
            return None
        raw = reader.read(key)
        assert c.digest(raw) == key
        return raw

    for r in rows:
        j = r["donor"] if arm == "displaced" else r["index"]
        src = rows[j]
        assert (
            src["index"] == j
            and src["domain"] == r["domain"]
            and src["group"] == r["group"]
        )
        if arm == "keyboard":
            p, q = texts(r)
            yield r, j, census.ink(p), list(map(census.ink, q))
        else:
            yield r, j, image(src["page"]), [image(k) for k in r["pictures"]]


def main(pin):
    assert pin == s.PLAN
    d = tm.read("census", course.LOCK)
    start = s.start(
        "sources",
        s.R / "reserve.py",
        tm.path("census"),
        tm.file(d, census.SOURCE),
        tm.R / "census.py",
        tm.R / "course.py",
        tm.R / "emit.py",
        old.ARCHIVE,
        census.d.CODE,
        census.d.PUBLIC,
        "equisymbol/visual_dialogue/ink.py",
        "radial/stream_folio.py",
    )
    rows = list(tm.rows(d, census.SOURCE))
    known = {r["index"]: (p, qs) for r, _, p, qs in old.cases("archive")}
    assert len(known) == 100 and len(rows) == 500
    stats = {k: Counter() for k in s.GROUPS}
    with TemporaryDirectory(dir=s.W) as temp:
        root = Path(temp) / "sources"
        root.mkdir()
        with ZipFile(root / "pixels.zip", "x") as z:
            save = old.Payloads(z)
            for i, r in enumerate(rows):
                assert r["index"] == i and r["prior"] == (i in known)
                group = s.GROUPS[0 if r["prior"] else 1]
                t, queries = texts(r)
                assert 0 < len(queries) <= 4
                if r["prior"]:
                    p, qs = known[i]
                else:
                    p = printout(t, r["id"], 0)
                    qs = [printout(q, r["id"], j + 1) for j, q in enumerate(queries)]
                assert len(qs) == len(queries)
                r.update(
                    group=group,
                    page=save(p) if p else None,
                    pictures=[save(v) if v else None for v in qs],
                )
                stats[group].update(
                    pages=1,
                    turns=len(qs),
                    later=len(qs) - 1,
                    missing_page=int(p is None),
                    missing_questions=qs.count(None),
                    short=int(len(qs) < 4),
                )
                if i % 100 == 99:
                    print(i + 1, save.size, flush=True)
        counts = rotate(rows)
        assert (
            all(
                n == (20 if k.startswith("archive/") else 80) for k, n in counts.items()
            )
            and len(counts) == 10
        )
        files = {
            ROWS: c.rows(root / "index.jsonl.gz", rows),
            ZIP: c.sha(root / "pixels.zip"),
        }
        assert not (s.W / "sources").exists()
        root.rename(s.W / "sources")
    s.finish(
        "sources",
        start,
        files=files,
        stats=stats,
        counts=counts,
        unique=len(save.seen),
        order=c.digest(
            repr(
                [
                    (
                        x["index"],
                        x["donor"],
                        c.digest(x["id"]),
                        x["page"],
                        x["pictures"],
                    )
                    for x in rows
                ]
            )
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
