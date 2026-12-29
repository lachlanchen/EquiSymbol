"""Reserve two questions per new document, screening the old course by actual text."""

import sys
from collections import Counter
from pathlib import Path

from research.question_change import paths
from research.quote_or_silence import source as q
from research.reading_transfer import overlap
from research.screen_glass import study as g
from research.screen_glass.reserve import norm, pieces
from research.visual_reading import reserve as printing

from . import study as s
from .study import c, key

NEWS = c.HOME / "new-questions"
VAL = NEWS / "quac-val-v0.2.json"
TRAIN = NEWS / "quac-train-v0.2.json"
SRCS = {
    str(VAL): "09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378",
    str(TRAIN): "ff5cca5a2e4b4d1cb5b5ced68b9fce88394ef6d93117426d6d4baafbcc05c56a",
    str(
        paths.POPULATION
    ): "1ac3ae22ad649dc1b48c40fc0f579afaaf1713558b45fdb106062a65ecb3d761",
    str(
        g.A / "reservation.json"
    ): "d4f0a4d221b8367cf4064e34543e30d421daacf5e52fddadd22cfa965c8dcb74",
    str(q.sources.OUT): q.base.POP,
    str(q.base.SUMMARY): q.COURSE,
    str(
        q.OUT / "source.json"
    ): "069d58b61c9629b027bf168cc9f35d425f80dc0c85ad49ce6a16bf5adf1f63fc",
    **g.SOURCE,
}
FACES = {str(Path("/usr/share/fonts") / f): h for f, _, h in printing.FONTS.values()}


def horizontal(s):
    return "".join(" " if x.isspace() else x for x in s)


def source(lang, train):
    p = (TRAIN if train else VAL) if lang == "en" else (g.TRAIN if train else g.DEV)
    for i, d in enumerate(c.read(p, SRCS[str(p)])["data"]):
        for j, r in enumerate(d["paragraphs"]):
            article = norm(d["title"] if lang == "en" else r["casename"])
            name = article if lang == "en" else d["caseid"]
            text = r["context"]
            if lang == "en":
                text = text.removesuffix("CANNOTANSWER")
                assert "CANNOTANSWER" not in text
            yield dict(
                language=lang,
                index=[i, j],
                name=name,
                article=article,
                passage=horizontal(text),
                qas=r["qas"],
            )


def annotation(q, p, lang):
    a = q["answers"]
    if lang == "en":
        n = sum(v["text"] == "CANNOTANSWER" for v in a)
        if not a:
            return None
        if n == len(a):
            return []
        if 2 * n >= len(a):
            return None
    else:
        missing = str(q["is_impossible"]).lower()
        assert missing in ("true", "false")
        if missing == "true":
            return []
    locations = set()
    for v in a:
        x = horizontal(v["text"])
        if (
            not x.strip()
            or len(x) > 96
            or x.strip() in ("CANNOTANSWER", "YES", "NO", "无答案")
        ):
            continue
        i = v["answer_start"]
        if not isinstance(i, int) or i < 0 or p[i : i + len(x)] != x:
            continue
        locations.add((i, i + len(x)))
    return [list(ab) for ab in sorted(locations)] or None


def qa(doc, train):
    lang, p = doc["language"], doc["passage"]
    key_doc = key("article", lang, doc["article"])
    for j, v in enumerate(doc["qas"]):
        question = horizontal(v["question"])
        if len(question) > 128 or not norm(question):
            continue
        sites = annotation(v, p, lang)
        if sites is None:
            continue
        rid = key(lang, "train" if train else "val", *doc["index"], j, str(v["id"]))
        yield dict(
            id=rid,
            group=key_doc,
            language=lang,
            question=question,
            site=j,
            sites=sites,
            absent=not bool(sites),
        )


def history():
    # Include every original question in a previously read Chinese case.
    used = set()
    docs = set()
    queries = set()

    def absorb(p, qs):
        docs.add(norm(p))
        queries.update(norm(q) for q in qs)

    train = set()
    for lang in s.LANG:
        for r in source(lang, True):
            train.add((lang, r["name"]))
            absorb(r["passage"], [v["question"] for v in r["qas"]])
    ah = c.read(g.EXT)["files"][g.LEDGER.name]
    bh = c.read(g.s.BIPAR / "data.json")["bindings"][str(g.s.TRAIN)]
    for d in c.read(g.s.TRAIN, bh)["data"]:
        for p in d["paragraphs"]:
            absorb(p["context"], [v["question"] for v in p["qas"]])
    for r in c.consume(g.LEDGER, ah):
        if r["lang"] == "zh":
            used.add(r["group"])
        absorb(r["text"], r["qs"])
    assert len(used) == 128
    old = c.read(g.PAN)
    prior = {v["passage"] for v in old if v["corpus"] == "cjrc-zh"}
    assert len(prior) == 27
    for r in old:
        absorb(r["passage"], [v["question"] for v in r["questions"]])
    for v in c.consume(
        g.W / "addresses.gz", c.read(g.A / "reservation.json")["files"]["addresses.gz"]
    ):
        used.add(v["source"])
    for d in c.read(g.DEV)["data"]:
        if d["caseid"] in used or d["paragraphs"][0]["context"] in prior:
            used.add(d["caseid"])
            for p in d["paragraphs"]:
                absorb(p["context"], [v["question"] for v in p["qas"]])
    population = c.read(q.sources.OUT)
    support = c.read(q.OUT / "source.json")
    transfer = c.read(paths.POPULATION)
    counts = {}
    for root, st, fs in [
        (
            q.sources.PRIVATE,
            population["private"],
            ["train.rows.gz", "calibration.rows.gz", "dev.sources.gz"],
        ),
        (q.PRIVATE, support["files"], ["transfer.gz"]),
        (paths.COURSE, transfer["private"], ["rows.jsonl.gz"]),
    ]:
        for f in fs:
            n = 0
            for r in c.consume(root / f, st[f]):
                absorb(r["passage"], [r["question"]])
                n += 1
            counts[f] = n
    assert counts["rows.jsonl.gz"] == 335002 and counts["train.rows.gz"] == 83148
    return used, train, docs, queries, counts


def select():
    used, train, docs, old, rec = history()
    count = dict(
        previous=len(used),
        training_ids=len(train),
        questions=len(old),
        paragraphs=len(docs),
        records=rec,
    )
    print("previous", count, flush=True)
    # Retain exact UTF-32 windows. Every hash hit is checked in full.
    groups = {k: list(source(k, False)) for k in s.LANG}
    want = {norm(r["passage"]) for a in groups.values() for r in a}
    shared = docs & want
    docs = list(docs)
    for j in range(0, len(docs), 18000):
        idx = overlap.Runs(docs[j : j + 18000])
        shared.update(p for p in want - shared if idx.hit(p))
        del idx
    del docs
    results = []
    chosen = set()
    pages = set()
    bits = set()
    for lang, records in groups.items():
        face = printing.Print(lang)
        roster = set()
        counts = Counter()

        def order(r):
            return key("page", lang, *r["index"], r["name"])

        for r in sorted(records, key=order):
            raw = r["passage"]
            u = norm(raw)
            if lang == "zh" and r["name"] in used:
                counts["prior"] += 1
                continue
            if (lang, r["name"]) in train:
                counts["key"] += 1
                continue
            if u in shared:
                counts["overlap"] += 1
                continue
            if not u or not r["article"] or len(raw) > 4096:
                counts["bounds"] += 1
                continue
            if not face.supports(raw):
                counts["unsupported"] += 1
                continue
            pairs = {}
            for v in sorted(qa(r, False), key=lambda v: v["id"]):
                z = v["question"]
                if (
                    norm(z) in old
                    or norm(z) in chosen
                    or norm(z) in {norm(y["question"]) for y in pairs.values()}
                ):
                    continue
                if face.supports(z):
                    pairs.setdefault(v["absent"], v)
            if len(pairs) != 2:
                counts["no_pair"] += 1
                continue
            if r["article"] in roster:
                counts["heading"] += 1
                continue
            if u in pages or not pieces(u).isdisjoint(bits):
                counts["linked"] += 1
                continue
            if len(roster) >= 128:
                counts["limit"] += 1
                continue
            roster.add(r["article"])
            pages.add(u)
            bits.update(pieces(u))
            counts["selected"] += 1
            for item in pairs.values():
                chosen.add(norm(item["question"]))
                results.append(
                    dict(**item, passage=raw, document=r["index"], order=order(r))
                )
        count[lang] = dict(counts)
        assert sum(counts.values()) == len(records)
        print(lang, dict(counts), flush=True)
    assert len(chosen) == len(results) and len(pages) * 2 == len(results)
    return sorted(results, key=lambda r: key("issue", r["id"])), count


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "reserve",
        s.R / "reserve.py",
        overlap.SOURCE,
        "research/reading_transfer/overlap.py",
        "research/visual_reading/reserve.py",
        "research/answer_transfer/printer.py",
        "research/screen_glass/reserve.py",
        "research/screen_glass/study.py",
        "research/visual_evidence/sources.py",
    )
    c.verify(SRCS)
    c.verify(FACES)
    b.update(SRCS)
    b.update(FACES)
    result, counts = select()
    assert result
    x, y = [], []
    for r in result:
        x.append({k: v for k, v in r.items() if k not in ("sites", "absent")})
        y.append({k: r[k] for k in ("id", "sites", "absent")})
    files = {a: c.rows(s.W / a, d) for a, d in [("sources.gz", x), ("answers.gz", y)]}
    addresses = [
        dict(
            id=r["id"],
            group=r["group"],
            lang=r["language"],
            page=c.digest(r["passage"]),
            question=c.digest(r["question"]),
            marks=[len(r["passage"]), len(r["question"])],
        )
        for r in result
    ]
    s.finish(
        "reserve",
        t,
        b,
        files=files,
        counts=counts,
        addresses=addresses,
        qualified=all(counts[k].get("selected", 0) >= 64 for k in s.LANG),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
