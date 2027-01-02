"""Build positive, negative and bilingual reading lessons with shared article splits."""

from collections import Counter, defaultdict
from functools import lru_cache

import pyarrow.parquet as pq

from research.evidence_pass import sources as ep
from research.visual_evidence import sources as origin
from research.open_reading import corpus as d
from research.reading_order import reserve as xq
from . import study as s
from .study import c

LIMIT = {
    "english": (6144, 12288),
    "translated": (6144, 12288),
    "checklist": (6144, 12288),
    "cmrc": (0, 6144),
    "paired": (3072, 8192),
}
CAL = 128
METHOD = "4b9d02fb1de723da54d82e968d1c678e03d9c01ef03f1e9afcac5a839ff1f261"
CODE = [
    "research/visual_evidence/sources.py",
    "research/evidence_pass/sources.py",
    "research/evidence_pass/study.py",
    "research/open_reading/corpus.py",
    s.xq.R / "reserve.py",
    s.R / "lessons.py",
    s.E / "tape.py",
    s.E / "__init__.py",
    s.E / "law.py",
    "equisymbol/paired_stream.py",
    *s.ph.CODE,
]


def rank(*args):
    return c.digest("answer-runs-30270308\0" + "\0".join(map(str, args)))


def publisher():
    """Local filenames are private. Public evidence records the original file digests."""
    return {
        f.name: c.sha(f)
        for f in (
            *ep.files(),
            *(c.check(*v["dev"]) for v in d.FILES.values()),
            *(
                c.check(xq.DATA / ("xquad." + k + ".json"), h)
                for k, h in xq.FILES.items()
            ),
        )
    }


def field(x):
    return d.signature((x or "").replace("_", " "))


class Exclude:
    def __init__(self, groups, fields):
        self.titles = set(groups) - {""}
        self.fields = set(fields) - {""}
        self.runs = d.Overlap(sorted(self.fields))

    @lru_cache(maxsize=120000)
    def bad_field(self, x):
        if x in self.fields:
            return "field"
        if self.runs.matches(x):
            return "passage47"
        return None

    def reason(self, x):
        if x["group"] in self.titles:
            return "title"
        return self.bad_field(d.signature(x["p"])) or self.bad_field(
            d.signature(x["q"])
        )

    def dimensions(self):
        return dict(titles=len(self.titles), fields=len(self.fields))


def withheld():
    """Only titles, questions and pages. No evaluation response fields."""
    titles = set()
    corpus = set()

    def pair(text, questions):
        corpus.add(d.signature(text))
        corpus.update(d.signature(q) for q in questions)

    for lang in ("en", "zh"):
        for _, t, p, qs in d.pages(lang, "dev"):
            titles.add(t)
            pair(p, (j["question"] for j in qs))
        for _, t, p, q in origin.official(lang, "dev"):
            titles.add(field(t))
            pair(p, [q["question"]])
        data = c.read(xq.DATA / ("xquad." + lang + ".json"), xq.FILES[lang])
        for row in data["data"]:
            titles.add(field(row.get("title")))
            for r in row["paragraphs"]:
                pair(r["context"], (a["question"] for a in r["qas"]))
    translation = pq.ParquetFile(
        c.check(ep.translation("validation"), ep.TRANS["validation"])
    )
    for chunk in translation.iter_batches(
        batch_size=512, columns=["context", "question"], use_threads=False
    ):
        for rec in chunk.to_pylist():
            if rec["context"] and rec["question"]:
                pair(rec["context"], [rec["question"]])
    for name in ("open-reading", "script-twins"):
        doc = s.camera.original(name + "/reservation")
        file = "sources.jsonl.gz"
        for row in c.consume(c.HOME / name / file, doc["files"][file]):
            pair(row["passage"], [k["text"] for k in row["items"]])
    name = "museum-screens"
    for doc in s.camera.original(name + "/reservation")["sources"]:
        capture = c.read(c.HOME / name / (doc["id"] + ".json"), doc["capture"])
        pair(capture["region"]["text"], doc["queries"])
    return Exclude(titles, corpus)


def available(stats):
    eng = {}
    for x in ep.bilingual("train", stats):
        if x["lang"] == "en":
            eng[x["id"]] = x
            yield "english", x
            continue
        yield "translated", x
        source = eng.get(x["id"])
        if source is not None:
            assert source["yes"] == x["yes"] and source["group"] == x["group"]
            if d.signature(source["q"]) == d.signature(x["q"]):
                stats["paired"]["unchanged_question"] += 1
            elif len(source["p"]) + len(x["q"]) <= d.CAP:
                yield "paired", dict(source, q=x["q"], uid=rank("cross", x["uid"]))
            else:
                stats["paired"]["overlength"] += 1
    for address, title, page, q in origin.official("zh", "train"):
        key = field(title) or d.signature(page)
        x = ep.surface(q, page, str(address), key, "zh", "du-train", stats["train_du"])
        if x:
            yield "checklist", x
    for uid, title, page, questions in d.pages("zh", "train"):
        for j, q in enumerate(questions):
            x = ep.surface(
                dict(q, is_impossible=False),
                page,
                f"{uid}/{j}",
                title or d.signature(page),
                "zh",
                "cmrc",
                stats["train_cmrc"],
            )
            if x:
                yield "cmrc", x


def batches(ink, screen, totals):
    pools = defaultdict(list)
    for name, x in available(totals):
        b = totals["filter_" + name]
        b["inputs"] += 1
        if x["yes"]:
            gold = next(
                (
                    w
                    for w in x["gold"]
                    if 1 <= len(w) <= d.SPAN
                    and w in x["p"]
                    and all(k in ink.destination for k in w)
                ),
                None,
            )
            if not gold:
                b["unwritable"] += 1
                continue
            x["answer"] = gold
        else:
            x["answer"] = ""
        # Rank by the original row identity only. Do not examine a model score.
        pools[ep.cal_title(x["group"]), name, x["yes"]].append(
            (rank(name, x["uid"]), x)
        )
    used = set()
    fit_groups = set()
    fit_fields = set()
    for cal in (False, True):
        protection = Exclude(fit_groups, fit_fields) if cal else None
        for name in LIMIT:
            for yes in (True, False):
                quota = CAL if cal else LIMIT[name][int(yes)]
                count = 0
                for key, x in sorted(pools[cal, name, yes], key=lambda e: e[0]):
                    if count >= quota:
                        break
                    b = totals["filter_" + name]
                    k = (x["p"], x["q"])
                    if k in used:
                        b["duplicate"] += 1
                        continue
                    exclusion = screen.reason(x)
                    if exclusion:
                        b["development_" + exclusion] += 1
                        continue
                    if cal and protection.reason(x):
                        b["training_overlap"] += 1
                        continue
                    if not cal:
                        fit_groups.add(x["group"])
                        fit_fields.update((d.signature(x["p"]), d.signature(x["q"])))
                    used.add(k)
                    count += 1
                    b[("check_" if cal else "fit_") + ("yes" if yes else "no")] += 1
                    yield dict(x, domain=name, calibration=cal, rank=key)
    totals["fit"].update(titles=len(fit_groups), surfaces=len(fit_fields))
    totals["held"].update(screen.dimensions())


def population(ink):
    stats = defaultdict(Counter)
    rows = list(batches(ink, withheld(), stats))
    assert len({x["uid"] for x in rows}) == len(rows)
    fit = {x["group"] for x in rows if not x["calibration"]}
    assert fit and not (fit & {x["group"] for x in rows if x["calibration"]})
    Exclude.bad_field.cache_clear()
    return rows, {k: dict(v) for k, v in stats.items()}
