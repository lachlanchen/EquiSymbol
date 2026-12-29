"""Continue the original order after replaying every previously admitted question."""

from collections import Counter
import sys
from research.reading_windows import reserve as r
from . import study as s
from .study import old, c


def addresses(data):
    return [
        dict(
            id=v["id"],
            group=v["group"],
            lang=v["language"],
            page=c.digest(v["passage"]),
            question=c.digest(v["question"]),
            marks=[len(v["passage"]), len(v["question"])],
        )
        for v in data
    ]


def screen():
    used, train, docs, prior, rec = r.history()
    counts = dict(
        previous=len(used),
        training_ids=len(train),
        questions=len(prior),
        paragraphs=len(docs),
        records=rec,
    )
    groups = {
        k: sorted(
            r.source(k, False), key=lambda x: old.key("page", k, *x["index"], x["name"])
        )
        for k in s.LANG
    }
    wanted = {r.norm(p["passage"]) for v in groups.values() for p in v}
    common = docs & wanted
    documents = list(docs)
    del docs
    for j in range(0, len(documents), 18000):
        index = r.overlap.Runs(documents[j : j + 18000])
        common.update(a for a in wanted - common if index.hit(a))
        del index
    del documents
    print("screen", counts, len(common), flush=True)
    chosen = set()
    page_ids = set()
    pieces = set()
    headings = set()
    rows = {}
    census = {}
    held_counts = {}
    for cohort in s.PANELS:
        data = []
        audit = {}
        for lang, records in groups.items():
            font = r.printing.Print(lang)
            n = Counter()
            for doc in records:
                name = doc["name"]
                text = doc["passage"]
                u = r.norm(text)
                if lang == "zh" and name in used:
                    n["prior"] += 1
                    continue
                if (lang, name) in train:
                    n["key"] += 1
                    continue
                if u in common:
                    n["overlap"] += 1
                    continue
                if not u or not doc["article"] or len(text) > 4096:
                    n["bounds"] += 1
                    continue
                if not font.supports(text):
                    n["unsupported"] += 1
                    continue
                pair = {}
                for v in sorted(r.qa(doc, False), key=lambda v: v["id"]):
                    q = r.norm(v["question"])
                    if (
                        q in prior
                        or q in chosen
                        or any(q == r.norm(p["question"]) for p in pair.values())
                    ):
                        continue
                    if font.supports(v["question"]):
                        pair.setdefault(v["absent"], v)
                if len(pair) != 2:
                    n["no_pair"] += 1
                    continue
                heading = (lang, doc["article"])
                if heading in headings:
                    n["heading"] += 1
                    continue
                if u in page_ids or not r.pieces(u).isdisjoint(pieces):
                    n["linked"] += 1
                    continue
                if n["selected"] >= 128:
                    n["limit"] += 1
                    continue
                headings.add(heading)
                page_ids.add(u)
                pieces.update(r.pieces(u))
                n["selected"] += 1
                for item in pair.values():
                    chosen.add(r.norm(item["question"]))
                    data.append(
                        dict(
                            **item,
                            passage=text,
                            document=doc["index"],
                            order=old.key("page", lang, *doc["index"], name),
                        )
                    )
            assert sum(n.values()) == len(records)
            audit[lang] = dict(n)
            print(cohort, lang, dict(n), flush=True)
        rows[cohort] = sorted(data, key=lambda x: old.key("issue", x["id"]))
        census[cohort] = audit
        held_counts[cohort] = dict(
            pages=len(page_ids), questions=len(chosen), runs=len(pieces)
        )
    counts.update(census["previous"])
    assert (
        2 * len(page_ids)
        == len(chosen)
        == 2 * len(headings)
        == sum(map(len, rows.values()))
    )
    return rows, counts, census, held_counts


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "reserve",
        old.path("reserve"),
        s.R / "reserve.py",
        old.R / "reserve.py",
        r.overlap.SOURCE.relative_to(r.overlap.SOURCE.cwd()),
        "research/reading_transfer/overlap.py",
        "research/visual_reading/reserve.py",
        "research/answer_transfer/printer.py",
        "research/screen_glass/reserve.py",
        "research/screen_glass/study.py",
        "research/visual_evidence/sources.py",
    )
    locked = old.read("reserve", s.RESERVE)
    c.verify(r.SRCS)
    c.verify(r.FACES)
    b.update(r.SRCS)
    b.update(r.FACES)
    rows, counts, stats, cumulative = screen()
    previous = rows["previous"]
    assert locked["counts"] == counts and locked["addresses"] == addresses(previous)
    assert len(previous) == 512
    subjects = set()
    ids = set()
    enroll = {}
    source = []
    targets = []
    for k in s.PANELS:
        enroll[k] = addresses(rows[k])
        assert subjects.isdisjoint(z["group"] for z in enroll[k])
        for v in rows[k]:
            assert v["id"] not in ids
            ids.add(v["id"])
            subjects.add(v["group"])
            source.append(
                dict(
                    panel=k,
                    **{u: w for u, w in v.items() if u not in ("sites", "absent")},
                )
            )
            targets.append(
                dict(panel=k, id=v["id"], sites=v["sites"], absent=v["absent"])
            )
    assert all(v == 2 for v in Counter(z["group"] for z in source).values())
    correct = {k: stats["further"][k].get("selected", 0) >= 64 for k in s.LANG}
    files = {
        name: c.rows(s.W / name, data)
        for name, data in [("sources.gz", source), ("targets.gz", targets)]
    }
    s.finish(
        "reserve",
        t,
        b,
        original=s.RESERVE,
        cohorts=enroll,
        counts=stats,
        cumulative=cumulative,
        files=files,
        confirmed=correct,
        agreements=len(previous),
        questions=len(source),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
