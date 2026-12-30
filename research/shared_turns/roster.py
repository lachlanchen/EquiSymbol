"""Exercise whole conversations on real development passages.

Use the training screen from the two preceding studies. The interface here
retains source fields only. Every target join comes after response closure.
"""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys

from research.reading_windows import reserve as q
from research.reading_reflow import study as reflow
from research.turn_memory import census
from . import study as s
from .study import c, old

SOURCE = "requests.gz"
PICTURES = "pages.zip"
VIEWS = ("clean", "jpeg")
LIMIT = 192


def strings(row):
    return [q.horizontal(v["question"]) for v in row["qas"]]


def projection(raw):
    return dict(
        index=raw["index"],
        lang=raw["language"],
        article=raw["article"],
        name=raw["name"],
        passage=raw["passage"],
        questions=strings(raw),
    )


def heading(r):
    return old.key("article", r["lang"], r["article"])


def sources(lang):
    return [projection(doc) for doc in q.source(lang, False)]


def screen():
    used, train, docs, queries, original = q.history()
    earlier = reflow.read("reserve", s.REPRINT)
    cohort = list(reflow.rows(earlier, "sources.gz"))
    assert len(cohort) == 1016
    ids = {(a["language"], *a["document"]) for a in cohort}
    titles = {a["group"] for a in cohort}
    assert len(ids) == len(titles) == 508
    docs.update(q.norm(a["passage"]) for a in cohort)
    queries.update(q.norm(a["question"]) for a in cohort)
    stories = census.s.read("census", s.CENSUS)
    for name in (census.SOURCE, census.FIT):
        for item in census.s.rows(stories, name):
            docs.add(q.norm(item["story"]))
            queries.update(
                q.norm(k["question" if name == census.SOURCE else "input_text"])
                for k in item["questions"]
            )

    def order(d):
        return old.key("page", d["lang"], *d["index"], d["name"])

    current = {lang: sorted(sources(lang), key=order) for lang in old.LANG}
    assert titles == {
        heading(k)
        for lang, rs in current.items()
        for k in rs
        if (lang, *k["index"]) in ids
    }
    # The case, not the paragraph, is the exclusion unit.
    for r in current["zh"]:
        if ("zh", *r["index"]) in ids:
            used.add(r["name"])
    related = {q.norm(r["passage"]) for rows in current.values() for r in rows}
    banned = related & docs
    n, m = len(docs), len(queries)
    bank = list(docs)
    del docs
    for start in range(0, len(bank), 18000):
        index = q.overlap.Runs(bank[start : start + 18000])
        banned.update(v for v in related - banned if index.hit(v))
        del index
    del bank
    output = []
    counts = {}
    group_sizes = Counter()
    seen, pages, fragments, asked = set(), set(), set(), set()
    for lang in old.LANG:
        reasons = Counter()
        hits = Counter()
        for r in current[lang]:
            p = q.norm(r["passage"])
            key = lang, r["name"]
            label = heading(r)
            if lang == "zh" and r["name"] in used:
                reasons["used_case"] += 1
            elif key in train:
                reasons["training"] += 1
            elif lang == "en" and label in titles:
                reasons["earlier_title"] += 1
            elif p in banned:
                reasons["overlap"] += 1
            elif (
                not p
                or len(r["passage"]) > 4096
                or not r["article"]
                or not r["questions"]
            ):
                reasons["bounds"] += 1
            elif key in seen or group_sizes[label] >= (1 if lang == "en" else 3):
                reasons["family"] += 1
            elif p in pages or not q.pieces(p).isdisjoint(fragments):
                reasons["shared_page"] += 1
            elif reasons["admitted"] >= LIMIT:
                reasons["limit"] += 1
            else:
                pages.add(p)
                fragments.update(q.pieces(p))
                group_sizes[label] += 1
                seen.add(key)
                reasons["admitted"] += 1
                hits["reused_heading"] += int(label in titles)
                hits["turns"] += len(r["questions"])
                hits["groups"] += int(group_sizes[label] == 1)
                for a in r["questions"]:
                    hits["earlier_question"] += int(q.norm(a) in queries)
                    hits["repeated"] += int(q.norm(a) in asked)
                    hits["out_of_range"] += int(not 1 <= len(a) <= 256)
                    asked.add(q.norm(a))
                output.append(dict(i=len(output), group=label, order=order(r), **r))
        assert sum(reasons.values()) == len(current[lang])
        counts[lang] = dict(screen=reasons, **hits)
    return output, counts, dict(passages=n, queries=m, earlier=original, run=47)


def assign(rows):
    for lang in old.LANG:
        rs = [r for r in rows if r["lang"] == lang]
        if len(rs) < 2:
            raise ValueError("Too few distinct pages")
        for j, r in enumerate(rs):
            donor = rs[(j + 1) % len(rs)]
            assert donor["passage"] != r["passage"] and donor["lang"] == r["lang"]
            r["donor"] = donor["i"]
    assert sorted(r["donor"] for r in rows) == list(range(len(rows)))


def media(rows):
    fonts = {lang: q.printing.Print(lang) for lang in old.LANG}
    coverage = Counter()
    path = s.W / PICTURES
    with ZipFile(path, "x", allowZip64=True) as h:
        for r in rows:
            lang = r["lang"]
            p = r["passage"]
            r["images"] = {}
            if fonts[lang].supports(p):
                im, pos = fonts[lang].print(p)
                assert len(pos) == len(p)
                for v in VIEWS:
                    blob = q.printing.encode(im, v)
                    r["images"][v] = c.digest(blob)
                    h.writestr(ZipInfo(f"{r['i']}/{v}"), blob)
                coverage[lang + "_captured"] += 1
            else:
                coverage[lang + "_missing"] += 1
    with ZipFile(path) as h:
        assert len(h.namelist()) == sum(len(r["images"]) for r in rows)
        for r in rows:
            for v, signature in r["images"].items():
                assert c.digest(h.read(f"{r['i']}/{v}")) == signature
    return dict(coverage)


def main(plan):
    assert plan == s.PLAN and __debug__
    t, b = s.begin(
        "roster",
        s.R / "roster.py",
        reflow.path("reserve"),
        reflow.R / "study.py",
        census.s.R / "study.py",
        census.s.path("census"),
        census.s.R / "census.py",
        old.R / "reserve.py",
        "research/screen_glass/reserve.py",
        "research/answer_transfer/printer.py",
        "research/reading_transfer/overlap.py",
        "research/reading_transfer/runs.cpp",
        "research/visual_reading/reserve.py",
    )
    c.verify(q.SRCS)
    c.verify(q.FACES)
    b.update(q.SRCS)
    b.update(q.FACES)
    rows, summary, exclusion = screen()
    print(summary, flush=True)
    assign(rows)
    start = perf_counter()
    photos = media(rows)
    elapsed = perf_counter() - start
    assert all(r["i"] == i for i, r in enumerate(rows))
    files = {SOURCE: c.rows(s.W / SOURCE, rows), PICTURES: c.sha(s.W / PICTURES)}
    assert list(s.rows(dict(files=files), SOURCE)) == rows
    size = sum((s.W / k).stat().st_size for k in files)
    s.finish(
        "roster",
        t,
        b,
        files=files,
        counts=summary,
        exclusion=exclusion,
        pages=len(rows),
        turns=sum(len(r["questions"]) for r in rows),
        pictures=photos,
        picture_s=elapsed,
        order=c.digest("".join(r["order"] for r in rows)),
        bytes=size,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
