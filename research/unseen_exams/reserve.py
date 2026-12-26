"""Construct the paired examination panel. Only this step sees keys before closure."""

from collections import Counter
from itertools import combinations
import re
from tempfile import TemporaryDirectory
from pathlib import Path

from research.novel_pages import reserve as old
from research.twin_print import pairs
from . import source, study as s
from .study import c, prior

CUE = re.compile("下列|以下|选项|说法|哪一项|哪个选项|哪项|选择|哪句|哪句话|哪一说法")


def materials():
    test = []
    for name in source.BLOBS:
        if name.endswith("-test"):
            for index, (parts, qa, key) in enumerate(source.corpus(name)):
                page = " ".join(parts)
                rank = c.digest("exam-29\n" + page)
                test.append((rank, name[0], index, key, page, qa))
    return sorted(test)


def added():
    for name in source.BLOBS:
        if not name.endswith("-test"):
            for parts, info, _ in source.corpus(name):
                yield " ".join(parts)
                yield from (q["question"] for q in info)
    for item in old.get():
        for page in item["paragraphs"]:
            yield page["context"]
            yield from (q["question"] for q in page["qas"])


def background(test):
    paragraphs = [dict(context=r[-2]) for r in test]
    fields, blocks, tally = old.screen([dict(paragraphs=paragraphs)])
    extra = {old.normal(v) for v in added()}
    keep = {k for p in paragraphs for k in pairs.wordsplit(old.normal(p["context"]))}
    blocks.update(k for f in extra for k in pairs.wordsplit(f) if k in keep)
    fields.update(extra)
    tally.update(fields=len(fields), shared=len(blocks))
    return fields, blocks, tally


def locations(p, answer):
    if not 0 < len("".join(answer.split())) <= 128:
        return []
    return [
        dict(start=i, stop=i + len(answer), text=answer)
        for i in range(len(p) - len(answer) + 1)
        if p.startswith(answer, i)
    ]


def options(p, qa, forbidden, gate, stats):
    proposals = []
    for j, row in enumerate(qa):
        q = row["question"]
        text = old.normal(q)
        if not text or text in forbidden or CUE.search(q) or gate.overlaps(q):
            stats["excluded"] += 1
            continue
        ref = locations(p, row["answer"])
        if not ref:
            stats["absent"] += 1
            continue
        try:
            inks = old.photos(p, q)
        except ValueError:
            stats["render"] += 1
            continue
        stats["eligible"] += 1
        proposals.append((text, dict(index=j, question=q, hashes=inks), ref))
    for a, b in combinations(proposals, 2):
        if a[0] == b[0] or "".join(a[2][0]["text"].split()) == "".join(
            b[2][0]["text"].split()
        ):
            continue
        if old.disjoint(a[2], b[2]):
            return (a, b)


def select(docs, fields, blocks, gate):
    taken = set()
    seen = set()
    overlap = set(blocks)
    pages = []
    answers = []
    stats = Counter()
    counted = Counter()
    for rank, g, i, k, p, qa in docs:
        key = old.normal(p)
        if len(pages) >= 96:
            stats["after_limit"] += 1
            continue
        if len(qa) < 2:
            stats["single_question"] += 1
            continue
        if not key or key in fields or k in taken or gate.overlaps(p):
            stats["blocked"] += 1
            continue
        if key in seen or not overlap.isdisjoint(pairs.wordsplit(key)):
            stats["shared"] += 1
            continue
        eligible = options(p, qa, fields | seen, gate, counted)
        if eligible is None:
            stats["no_pair"] += 1
            continue
        meta = dict(id=rank, index=len(pages), genre=g, ordinal=i, key=c.digest(k))
        pages.append(dict(meta, passage=p, prompts=[a[1] for a in eligible]))
        answers.append(dict(meta, gold=[a[2] for a in eligible]))
        taken.add(k)
        seen.add(key)
        seen.update(a[0] for a in eligible)
        overlap.update(pairs.wordsplit(key))
        stats["selected"] += 1
    assert sum(stats.values()) == len(docs)
    return pages, answers, dict(documents=stats, questions=counted)


def main():
    start = s.begin("reservation")
    if s.SOURCE.exists():
        raise FileExistsError(s.SOURCE)
    pinned = source.fetch()
    gate = old.guard()
    docs = materials()
    fields, blocks, old_checks = background(docs)
    bind = pinned | s.bind(
        s.R / "source.py",
        s.R / "reserve.py",
        prior.R / "reserve.py",
        "research/twin_print/pairs.py",
        old.GATE,
        prior.TRIAL,
        *(
            prior.HERE / f"data/raw/bipar/Monolingual_ZH_{stage}.json"
            for stage in prior.OLD
        ),
        *(pairs.ORIGINAL / f"cmrc2018_{k}.json" for k in pairs.FILES),
        c.E / "training.json",
        c.W / "training.jsonl.gz",
    )
    pages, answers, stats = select(docs, fields, blocks, gate)
    with TemporaryDirectory(dir=s.W) as temp:
        root = Path(temp) / "roster"
        root.mkdir()
        files = {
            k.name: c.rows(root / k.name, data)
            for k, data in [(s.PAGES, pages), (s.KEYS, answers)]
        }
        root.rename(s.SOURCE)
    s.publish(
        "reservation",
        start,
        bind,
        release=source.REVISION,
        history=old_checks,
        source_documents=len(docs),
        available=sum(len(d[-1]) for d in docs),
        scan=stats,
        genres=Counter(x["genre"] for x in pages),
        files=files,
        documents=len(pages),
        paired=len(pages) >= 16,
        primary=len(pages) >= 32,
    )


if __name__ == "__main__":
    main()
