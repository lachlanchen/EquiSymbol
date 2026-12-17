"""Recover full training articles and two independent questions per new article."""

from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from research.overlap_reading import select as old
from research.reading_transfer import sources, corpus
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

RULE = "0e1d8b55cf9f72132ecb3843137f30615dce3bb4c8d5f07d74170e7f40c8a980"
TRAIN = "f1ccbf2d259ce1094aacde21a53592894248e5778814205dac94f0b086dbe968"
DEV = "66bfb10cab2029bbc7d1afaece20c35fac341b1c179d15b70fde22a207f096ae"
LONG = "11bbbc5a46cc1db4fb522208b6007bac0573499c0fddf01606bf4085259f14e5"
PRIOR = "2f4094e657031914f29767ce4b93fd3f9bc26db6dc4593609ea3ce53e40aafa5"
HOME = Path(".local/stream-v1/article-scale/")
PUBLIC = Path("evidence/stream-v1/article-scale/")
RAW = HOME / "NewsQA.jsonl.gz"
FIT = HOME / "articles.jsonl.gz"
QUESTIONS = HOME / "requests.json"
REF = HOME / "references.json"
OUT = PUBLIC / "sources.json"
last = old.last
basis = old.basis
prior = last.prior
horizontal = last.horizontal
norm = old.norm


def digest(text):
    return sha256(text.encode()).hexdigest()


def bindings():
    if not __debug__ or sha(PUBLIC / "protocol.md") != RULE or sha(RAW) != DEV:
        raise ValueError("Verify source and registration")
    assert sha(sources.archives.path("NewsQA")) == TRAIN and sha(old.OUT) == LONG
    assert sha(corpus.OUT) == prior.POPULATION
    return dict(
        protocol=RULE,
        train=TRAIN,
        dev=DEV,
        reader_training=prior.POPULATION,
        long=LONG,
        early=old.EARLIER,
        code={
            str(f): sha(f)
            for f in (
                "research/article_scale/sources.py",
                "research/overlap_reading/select.py",
                "research/reading_transfer/sources.py",
                "research/reading_confirmation/reserve.py",
                "research/visual_reading/reserve.py",
                "research/answer_transfer/sources.py",
                "research/answer_transfer/printer.py",
            )
        },
    )


def training(meta, faces, count, limit=4096):
    target = {
        r["ordinal"]: r
        for r in load_rows(corpus.ROWS, meta["private"][corpus.ROWS.name])
        if r["corpus"] == "NewsQA"
    }
    assert len(target) == 70116
    current = None
    for i, (uid, context, prompt, answers) in enumerate(sources.extra("NewsQA")):
        if i not in target:
            continue
        ref = target.pop(i)
        assert ref["source_id"] == uid and ref["question"] == prompt
        assert ref["document"] == sources.stamp(context)
        at = ref["start"]
        assert ref["passage"] == context[at : at + len(ref["passage"])]
        if current != context:
            page = horizontal(context)
            current = context
            printable = 961 <= len(page) <= limit and faces.supports(page)
            key = digest(page)
        if not 961 <= len(page) <= limit:
            count["length"] += 1
            continue
        q = horizontal(prompt)
        if not 1 <= len(q) <= 256 or not norm(q):
            count["prompt_width"] += 1
            continue
        if not printable or not faces.supports(q):
            count["unsupported"] += 1
            continue
        original = sources.addressed(context, answers, Counter())
        assert all((at + s // 96, at + s // 96 + s % 96 + 1) in original for s in ref["sites"])
        spans = sorted(
            {
                (a, b)
                for i0, i1 in original
                if context[i0:i1].strip()
                for a in sources.placements(page, page[i0:i1])
                for b in (a + i1 - i0,)
            }
        )
        if not spans:
            count["empty_answer"] += 1
            continue
        count["kept"] += 1
        yield dict(id=key, ordinal=i, uid=uid, passage=page, question=q, sites=spans)
    assert not target and sum(count.values()) == 70116


def supplied(question, source):
    valid = set(question["answers"])
    spans = []
    for answer in question["detected_answers"]:
        word = answer["text"]
        if word not in valid or len(word) > 96 or not word.strip():
            continue
        for a, b in answer["char_spans"]:
            if 0 <= a <= b < len(source) and source[a : b + 1] == word:
                spans.append(dict(text=horizontal(word), answer_start=a))
    return dict(id=question["qid"], question=horizontal(question["question"]), answers=spans)


def raw_development():
    with gzip.open(RAW, "rt") as fh:
        header = json.loads(next(fh))["header"]
        assert header["dataset"] == "NewsQA" and header["split"] == "dev"
        for line in fh:
            row = json.loads(line)
            page = horizontal(row["context"])
            yield ("en-newsqa", digest(page), page, [supplied(q, row["context"]) for q in row["qas"]])


def original_training():
    with gzip.open(sources.archives.path("NewsQA"), "rt") as f:
        next(f)
        for line in f:
            row = json.loads(line)
            for q in row["qas"]:
                yield dict(passage=row["context"], question=q["question"])


def history(raw, meta):
    hits, blocked, census = old.first.overlap(raw)
    earlier = last.old
    cohorts = (
        old.first.inputs(earlier.PREVIOUS),
        earlier.inputs(basis.PREVIOUS),
        basis.inputs(prior.PREVIOUS),
        prior.inputs(last.PREVIOUS),
        last.inputs(old.EARLIER),
        old.inputs(LONG),
    )
    previous = earlier.History(blocked)
    for cohort in cohorts:
        for row in cohort:
            previous.remember(row["id"], row["passage"], row["questions"])
    pages = [row[2] for row in raw]
    supplement = read(last.supplementary.PUBLIC / "population.json")
    oldq, more = basis.course(pages, prior.earlier_requests(meta, supplement))
    original, full = basis.course(pages, original_training(), chunk=2000)
    previous.questions.update(oldq | original)
    info = dict(
        census=census,
        prior_cohorts=list(map(len, cohorts)),
        original=len(full),
        training=len(more),
        previous=len(hits),
        questions=len(previous.questions),
    )
    return previous, hits | more | full, info


def development(meta, faces):
    raw = list(raw_development())
    count = Counter()
    assert sum(len(qs) for _, _, _, qs in raw) == 4212
    count["documents"] = len(raw)
    previous, hits, info = history(raw, meta)
    req, labels = [], []
    for i, (key, uid, page, queries) in sorted(enumerate(raw), key=lambda x: x[1][1]):
        if not 961 <= len(page) <= 4096:
            count["length"] += 1
        elif i in hits:
            count["history"] += 1
        elif not faces.supports(page):
            count["unsupported"] += 1
        elif previous.overlaps(page):
            count["repeat_or_prior"] += 1
        elif len(req) >= 320:
            count["over_cap"] += 1
        else:
            pair = old.pair(page, queries, faces, previous.questions, count)
            if pair is None:
                count["unpaired"] += 1
                continue
            prompts = [x[0] for x in pair]
            req.append(dict(key=key, id=uid, passage=page, questions=prompts))
            labels.append(dict(key=key, id=uid, ids=[x[1] for x in pair], targets=[x[2] for x in pair]))
            previous.remember(uid, page, prompts)
            count["kept"] += 1
    assert old.first.inputs_are_closed(req, labels)
    assert sum(
        count[name]
        for name in (
            "history",
            "length",
            "unsupported",
            "repeat_or_prior",
            "over_cap",
            "unpaired",
            "kept",
        )
    ) == len(raw)
    return req, labels, count, info


def check(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Verify article roster SHA")
    doc = read(OUT)
    assert bindings() == doc["bindings"] and doc["inputs"] == sha(QUESTIONS)
    return doc


def main(rule):
    if not rule or rule != RULE or any(p.exists() for p in [OUT, REF, QUESTIONS, FIT]):
        raise ValueError("Require the signed rule and new destination")
    root = cpu()
    t = perf_counter()
    fixed = bindings()
    faces = basis.Both("en")
    meta = corpus.verified(prior.POPULATION)
    count = Counter()
    train = save_rows(FIT, training(meta, faces, count))
    print("eligible", count, flush=True)
    x, y, news, info = development(meta, faces)
    write(QUESTIONS, x)
    write(REF, y)
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            bindings=fixed,
            fit=train,
            training=count,
            development=news,
            prior=info,
            inputs=sha(QUESTIONS),
            targets=sha(REF),
            addresses=[dict(id=u["id"], questions=list(map(digest, u["questions"]))) for u in x],
            cost=cost,
        ),
    )
    assert check(sha(OUT))["training"] == count
    print("terminal", news, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
