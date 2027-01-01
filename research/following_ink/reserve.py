"""An unabridged, private WMT25 partition. No predictions or target labels escape."""

from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_STORED
import sys

import orjson
from equisymbol.ink_translation import addresses as a
from equisymbol.following_ink.runs import fields
from research.open_reading import reserve as print_source
from . import study as s
from .study import c, course

ROWS = "windows.jsonl.gz"
PHOTOS = "windows.zip"
BLOCK = "exclusion.json"
INDEX = "documents.jsonl.gz"


def docs(table):
    for i, line in enumerate(c.check(s.WMT, s.WMT_SHA).open("rb")):
        x = orjson.loads(line)
        if x["src_lang"] != "en" or x["tgt_lang"] != "zh_CN":
            continue
        assert list(x["refs"]) == ["refA"] and x["refs"]["refA"]["ref"].strip()
        # One byte per visible position, even for a shape without a name.
        printed = a.printed(x["src_text"])
        y = bytes(
            ord(letter) if 32 <= ord(letter) < 127 else a.LOST for letter in printed
        )
        assert len(printed) == len(y)
        windows = list(fields(y, table))
        stop = 0
        for left, r in windows:
            assert stop <= left < r <= len(y) and y[stop:left] in (b"", b" ")
            stop = r
        assert stop == len(y)
        yield dict(
            line=i,
            hash=c.digest(line),
            group=c.digest(x["doc_id"]),
            domain=x["domain"],
            order=c.digest("visible-copy:20270102:" + x["doc_id"]),
            blocks=windows,
            text=printed,
            bytes=y,
            ref=x["refs"]["refA"]["ref"],
        )


def overlaps(plan, data, table, ink):
    first, second, sub = (defaultdict(set) for _ in range(3))
    raw = set()
    for row in plan:
        key = row["group"]
        text = course.norm(row["text"])
        second[course.norm(row["ref"])].add(key)
        for left, r in row["blocks"]:
            norm = course.norm(row["text"][left:r])
            if norm:
                first[norm].add(key)
        for i in range(len(text) - 47):
            sub[text[i : i + 48]].add(key)
    blocked = set()
    dates = defaultdict(set)
    why = Counter()
    called = Counter()
    assert len(data) == 1358079
    for i, rec in enumerate(data):
        a0, _, b = map(int, rec["meta"][:3])
        x, y = course.paired(
            table.unpack(rec["clean"][:a0].tolist()).decode("ascii"),
            "".join(map(ink.names.__getitem__, rec["reply"][: b - 1].tolist())),
        )
        found = set()
        for k, z in (("window", first.get(x)), ("reference", second.get(y))):
            if z:
                found.update(z)
                why[k] += 1
                dates[k].update(z)
        hits = set()
        for j in range(len(x) - 47):
            col = x[j : j + 48]
            if col in sub:
                hits.update(sub[col])
        if hits:
            found.update(hits)
            dates["run48"].update(hits)
            why["run48"] += 1
        if found:
            raw.update(found)
            blocked.add(i)
            called["fit" if i % 1024 else "calibration"] += 1
        if i % 200000 == 0:
            print("screen", i, flush=True)
    summary = dict(
        enrolled=len(data),
        rows=len(blocked),
        matched=why,
        by_fold=called,
        documents=len(raw),
        groups={k: len(v) for k, v in dates.items()},
    )
    return sorted(blocked), raw, summary


def materials(fp, plan, blocked):
    seen = set()
    with ZipFile(fp, "w", compression=ZIP_STORED) as store:
        for i, row in enumerate(plan):
            g = row["group"]
            for j, (left, r) in enumerate(row["blocks"]):
                v = row["text"][left:r]
                # Print every source mark as given. Keep unsupported forms visible
                # as the available font presents them, including missing-glyph boxes.
                raw = print_source.print_page(v, "en")
                key = c.digest(raw)
                if key not in seen:
                    store.writestr(ZipInfo(key + ".png"), raw)
                seen.add(key)
                yield dict(
                    group=g,
                    domain=row["domain"],
                    ordinal=i,
                    section=j,
                    id=c.digest(g + "/" + str(j)),
                    order=row["order"],
                    first=left,
                    last=r,
                    unknown=row["bytes"][left:r].count(a.LOST),
                    raw=row["bytes"][left:r].decode("ascii"),
                    prompt=v,
                    photo=key,
                    overlap=g in blocked,
                )


def main(pin):
    t, b = s.begin(
        "reservation",
        s.R / "reserve.py",
        s.E / "runs.py",
        c.check(s.path("bank"), pin),
        s.initial.path("course"),
        s.earlier.R / "reserve.py",
        Path(print_source.FACES["en"][0]),
    )
    s.read("bank", pin)
    original = s.inventory()
    table = a.Runs(original["runs"])
    ink = a.Surface(original["grid"])
    plan = list(docs(table))
    assert len(plan) == len(set(x["group"] for x in plan)) == 87
    data = course.open_data(s.prior("course"))
    hits, blocked, report = overlaps(plan, data, table, ink)
    rows = []

    def store(out):
        rows.extend(materials(out, plan, blocked))

    manifest = [
        dict(
            line=x["line"],
            hash=x["hash"],
            group=x["group"],
            domain=x["domain"],
            overlap=x["group"] in blocked,
            sections=len(x["blocks"]),
            order=x["order"],
        )
        for x in plan
    ]
    files = {
        PHOTOS: c.install(s.W / PHOTOS, store),
        ROWS: c.rows(s.W / ROWS, rows),
        BLOCK: c.save(s.W / BLOCK, hits),
        INDEX: c.rows(s.W / INDEX, manifest),
    }
    assert (
        len(rows)
        == sum(x["sections"] for x in manifest)
        == len(set(x["id"] for x in rows))
    )
    domains = Counter(x["domain"] for x in plan)
    stats = dict(
        documents=len(manifest),
        sections=len(rows),
        unidentified=sum(x["unknown"] for x in rows),
        domains=domains,
        characters=sum(len(x["text"]) for x in plan),
    )
    print(report, stats, flush=True)
    s.finish(
        "reservation",
        t,
        b,
        bank=pin,
        index=manifest,
        files=files,
        screen=report,
        course=s.OLD["course"],
        counts=stats,
        source=s.WMT_SHA,
        url=s.WMT_URL,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
