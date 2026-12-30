"""All source contexts in published order. No reading of answer fields."""

from collections import defaultdict, Counter
import json
import sys
from zipfile import ZipFile
from research.reading_volume import reserve as original
from research.reading_volume.reserve import (
    lines,
    census,
    team,
    source,
    clean,
    Screen,
    passage,
    scientific,
    turns,
    N,
    P,
)
from . import study as s
from .study import c

DATA = "documents.jsonl.gz"
COUNTS = {k: (200, 200) for k in s.LANG}


def name(lang):
    return "data/" + dict(en="hotpotqa", zh="dureader")[lang] + ".jsonl"


def compared():
    for d in original.inputs():
        yield d["body"], (q["text"] for q in d["questions"])


def inputs():
    docs = []
    with ZipFile(c.check(source.FILE, source.SHA)) as archive:
        for lang in s.LANG:
            grouping = {}
            ids = set()
            for i, raw in enumerate(archive.read(name(lang)).splitlines()):
                row = json.loads(raw)
                title, query, passage = row["_id"], row["input"], row["context"]
                del row
                assert title and title not in ids
                assert 0 < len(query) <= 256 and passage.strip() and query.strip()
                ids.add(title)
                if passage not in grouping:
                    grouping[passage] = dict(
                        key=c.digest(passage),
                        language=lang,
                        ordinal=len(grouping),
                        body=clean(passage),
                        questions=[],
                    )
                grouping[passage]["questions"].append(
                    dict(id=title, position=i, key=c.digest(query), text=clean(query))
                )
            assert COUNTS[lang] == (len(grouping), len(ids))
            rows = list(grouping.values())
            for i, doc in enumerate(rows):
                j = (i + 1) % len(rows)
                assert doc["body"] != rows[j]["body"]
                doc["partner"] = j
            docs.extend(rows)
    assert len({d["key"] for d in docs}) == len(docs)
    return docs


def read(record, lang):
    rows = [d for d in s.rows(record, DATA) if d["language"] == lang]
    assert (len(rows), sum(len(r["questions"]) for r in rows)) == COUNTS[lang]
    return rows


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "source",
        s.R / "reserve.py",
        "research/paired_type/source.py",
        c.check(source.FILE, source.SHA),
        "research/reading_reflow/strips.py",
        "research/printed_lines/strips.py",
        "research/reading_windows/build.py",
        "research/turn_memory/census.py",
        c.check(team.path("course"), s.COURSE),
        c.check(census.s.path("census"), s.CENSUS),
        c.check(lines.raw.W / "train.jsonl.gz", lines.TRAIN),
    )
    docs = inputs()
    report = {}
    counts = {}
    screen = Screen(docs)
    for title, rows in (
        ("passages", passage),
        ("stories", turns),
        ("papers", scientific),
        ("multifield", compared),
    ):
        result = screen.compare(rows())
        report[title] = result
        by_lang = defaultdict(Counter)
        for i, r in enumerate(docs):
            flags = r.setdefault("flags", {})
            flags[title] = dict(
                whole=i in result["duplicate"], run=i in result["shared"]
            )
            questions = sum(q["id"] in result["same"] for q in r["questions"])
            for q in r["questions"]:
                q.setdefault("matches", {})[title] = q["id"] in result["same"]
            by_lang[r["language"]].update(flags[title] | dict(questions=questions))
        counts[title] = dict(
            fields=result["fields"],
            questions=result["questions"],
            distinct=result["distinct"],
            exposure=dict(by_lang),
        )
        print(title, counts[title], flush=True)
    files = {
        DATA: c.rows(s.W / DATA, docs),
        "overlap.json": c.save(s.W / "overlap.json", report),
    }
    assert len(docs) == 400 and sum(len(d["body"]) for d in docs) == 14438286
    assert docs == sum([read(dict(files=files), lang) for lang in s.LANG], [])
    s.finish(
        "source",
        t,
        b,
        files=files,
        counts=COUNTS,
        archive=source.SHA,
        revision=source.REV,
        comparison=counts,
        shared=N,
        seed=P,
        documents=len(docs),
        questions=sum(len(r["questions"]) for r in docs),
    )


if __name__ == "__main__":
    main(sys.argv[1])
