"""Rebuild original question/interval addresses and screen new training documents."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import numpy as np
import pyarrow.parquet as pq

from research import enroll_stream_votes as dv
from research.stream_held import norm
from research.pooled_reader import index as old
from research.stream_legend import read

from . import archives

WIDTH = 96
CAPACITY = 960
NEW = (*archives.FILES, "DuReader")
PREVIOUS = ("SQuAD", "CMRC", "DRCD")
ZH = {"CMRC", "DRCD", "DuReader"}


def stamp(*values):
    return sha256(
        json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    ).hexdigest()


def placements(text, target):
    if not target:
        return
    start = 0
    while (found := text.find(target, start)) >= 0:
        yield found
        start = found + 1


def ranges(length, room):
    if length <= room:
        return range(1)
    stride = max(1, room // 2)
    starts = list(range(0, length - room + 1, stride))
    if starts[-1] != length - room:
        starts.append(length - room)
    return starts


def addressed(context, alternatives, stats):
    words = set()
    for word, start, stop in alternatives:
        stats["annotations"] += 1
        if not (0 <= start < stop <= len(context)) or context[start:stop] != word:
            stats["mismatched"] += 1
        elif len(word) > WIDTH:
            stats["long"] += 1
        else:
            words.add(word)
    return sorted((i, i + len(word)) for word in sorted(words) for i in placements(context, word))


def section(context, question, addresses, uid):
    room = CAPACITY - len(question)
    if room <= 0 or not question or not context:
        return None
    starts = ranges(len(context), room)
    choices = [i for i in starts if any(i <= s and e <= i + room for s, e in addresses)]
    if not choices:
        return None
    at = min(choices, key=lambda i: stamp("section-v1", uid, i))
    sites = [(s - at) * WIDTH + e - s - 1 for s, e in addresses if at <= s and e <= at + room]
    return at, context[at : at + room], sites


def extra(corpus):
    if corpus == "DuReader":
        for art in read(dv.RAW / "dureader-train.json")["data"]:
            for p in art["paragraphs"]:
                for q in p["qas"]:
                    yield (
                        q["id"],
                        p["context"],
                        q["question"],
                        [
                            (a["text"], a["answer_start"], a["answer_start"] + len(a["text"]))
                            for a in q["answers"]
                        ],
                    )
    elif corpus == "AdversarialQA":
        data = pq.ParquetFile(archives.path(corpus))
        for batch in data.iter_batches(batch_size=512, use_threads=False):
            for r in batch.to_pylist():
                assert r["metadata"]["split"] == "train"
                a = r["answers"]
                yield (
                    r["id"],
                    r["context"],
                    r["question"],
                    [(w, i, i + len(w)) for w, i in zip(a["text"], a["answer_start"], strict=True)],
                )
    else:
        with gzip.open(archives.path(corpus)) as f:
            header = json.loads(next(f))["header"]
            assert (
                header["dataset"] == corpus and header.get("mrqa_split", header.get("split")) == "train"
            )
            for line in f:
                r = json.loads(line)
                for q in r["qas"]:
                    options = [
                        (d["text"], s, e + 1)
                        for d in q["detected_answers"]
                        if d["text"] in q["answers"]
                        for s, e in d["char_spans"]
                    ]
                    yield q["qid"], r["context"], q["question"], options


def previous():
    base = old.pairs.old
    en, _ = base.rows()
    zh = np.fromfile(old.older.STORE / "roster", old.older.INDEX)[::2]
    files = (base.DIR, old.older.STORE)
    answer = [np.fromfile(dir / "positions", "<u4") for dir in files]
    for t, j, q, p in old.original():
        r = (zh if t else en)[j]
        assert int(r["task"]) == t and len(q) == int(r["question"]) and len(p) == int(r["page"])
        start = int(r["start"])
        labels = answer[int(bool(t))][start : start + int(r["count"])].tolist()
        # Both historical tables store offsets relative to the document.
        assert labels and all(i + w + 1 <= len(p) for i, w in (divmod(site, WIDTH) for site in labels))
        yield PREVIOUS[t], j, q, p, labels


def output(corpus, identifier, ordinal, q, p, sites, at, full):
    assert min(sites) >= 0 and len(set(sites)) == len(sites)
    return dict(
        corpus=corpus,
        source_id=identifier,
        ordinal=ordinal,
        question=q,
        passage=p,
        sites=sorted(sites),
        start=at,
        document=full,
    )


def collect(screen, summary):
    oldq = set()
    oldp = set()
    seen = set()
    counters = {name: Counter() for name in (*PREVIOUS, *NEW)}
    for corpus, j, q, p, labels in previous():
        counter = counters[corpus]
        counter["original"] += 1
        question = stamp(norm(q))
        page = stamp(norm(p))
        oldp.add(page)
        oldq.add(question)
        key = page, question
        if key in seen:
            counter["duplicate"] += 1
            continue
        seen.add(key)
        counter["kept"] += 1
        yield output(corpus, j, j, q, p, labels, 0, stamp(p))
    assert [counters[k]["original"] for k in PREVIOUS] == [57820, 9608, 20538]
    print("previous", len(seen), flush=True)

    @lru_cache(maxsize=2048)
    def page_screen(p):
        if stamp(norm(p)) in oldp:
            return "old_passage"
        return screen.check(p)

    for corpus in NEW:
        counter = counters[corpus]
        for j, (identifier, context, q, values) in enumerate(extra(corpus)):
            counter["raw"] += 1
            key = stamp(corpus, j, identifier)
            problem = screen.check(q, True)
            if problem:
                counter["question_" + problem] += 1
                continue
            question = stamp(norm(q))
            if question in oldq:
                counter["old_question"] += 1
                continue
            problem = page_screen(context)
            if problem:
                counter["document_" + problem] += 1
                continue
            addresses = addressed(context, values, counter)
            if not addresses:
                counter["unaddressed"] += 1
                continue
            part = section(context, q, addresses, key)
            if part is None:
                counter["no_room"] += 1
                continue
            at, p, sites = part
            if p != context:
                problem = page_screen(p)
                if problem:
                    counter["section_" + problem] += 1
                    continue
            k = (stamp(norm(p)), question)
            if k in seen:
                counter["duplicate"] += 1
                continue
            seen.add(k)
            counter["kept"] += 1
            counter["sliced"] += int(p != context)
            yield output(corpus, identifier, j, q, p, sites, at, stamp(context))
        print("screened", corpus, counter["raw"], counter["kept"], flush=True)
    for corpus, c in counters.items():
        # Annotations and truncations are secondary counts, not additional requests.
        rejected = sum(
            v
            for k, v in c.items()
            if k not in {"original", "raw", "annotations", "mismatched", "long", "sliced"}
        )
        assert rejected == c.get("raw", c.get("original"))
        summary[corpus] = dict(c)
