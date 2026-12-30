"""Reserve every MultiFieldQA document and verify overlap without using answer keys."""

from collections import defaultdict, Counter
from hashlib import sha256
import json
import sys
import unicodedata
from zipfile import ZipFile

from research.paired_type import source
from research.printed_lines import strips as lines
from research.reading_reflow import strips as book
from research.turn_memory import census
from research.reading_windows import study as team

from . import study as s
from .study import c

DATA = "documents.jsonl.gz"
COUNTS = {"en": (112, 150), "zh": (142, 200)}
N = 47
P = 24


def name(lang):
    if lang not in s.LANG:
        raise ValueError(lang)
    return f"data/multifieldqa_{lang}.jsonl"


def norm(text):
    return "".join(
        x for x in unicodedata.normalize("NFKC", text).casefold() if x.isalnum()
    )


def clean(text):
    return "".join(" " if x.isspace() else x for x in text)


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


class Screen:
    """A 47-mark match spans a complete aligned 24-mark seed.

    The first aligned mark is at most 23 places past its start. A seed alone
    earns no hit. Extend the exact left and right overlap to verify.
    """

    def __init__(self, documents):
        self.bodies = [norm(d["body"]) for d in documents]
        self.seeds = defaultdict(list)
        self.whole = defaultdict(list)
        self.queries = defaultdict(list)
        for k, (doc, b) in enumerate(zip(documents, self.bodies, strict=True)):
            self.whole[b].append(k)
            for i in range(0, len(b) - P + 1, P):
                self.seeds[b[i : i + P]].append((k, i))
            for q in doc["questions"]:
                self.queries[norm(q["text"])].append(q["id"])

    def hits(self, passage, skip):
        if len(passage) < N:
            return
        for i in range(len(passage) - P + 1):
            for k, j in self.seeds.get(passage[i : i + P], ()):
                if k in skip:
                    continue
                doc = self.bodies[k]
                a = 0
                while a < min(j, i, N - P) and doc[j - a - 1] == passage[i - a - 1]:
                    a += 1
                w = passage[i - a : i - a + N]
                if len(w) == N and w == doc[j - a : j - a + N]:
                    yield k, j - a, i - a
                    skip.add(k)

    def compare(self, course):
        exact = set()
        shared = set()
        question = set()
        matched = []
        seen = set()
        q_count = records = 0
        for body, questions in course:
            records += 1
            for q in questions:
                q_count += 1
                question.update(self.queries.get(norm(q), ()))
            if not body:
                continue
            addr = sha256(body.encode()).digest()
            if addr in seen:
                continue
            seen.add(addr)
            z = norm(body)
            exact.update(self.whole.get(z, ()))
            for k, j, i in self.hits(z, shared):
                matched.append(
                    dict(
                        index=k,
                        offset=j,
                        other=i,
                        training=addr.hex(),
                        shared=c.digest(z[i : i + N]),
                    )
                )
        assert len(matched) == len(shared)
        return dict(
            fields=records,
            questions=q_count,
            distinct=len(seen),
            hits=matched,
            duplicate=sorted(exact),
            shared=sorted(shared),
            same=sorted(question),
        )


def passage():
    for r in book.source():
        yield r["passage"], (r["question"],)


def scientific():
    for r in c.consume(lines.raw.W / "train.jsonl.gz", lines.TRAIN):
        yield (
            " ".join(x[2] for x in r["locations"]),
            (q["body"] for q in r["questions"]),
        )


def turns():
    enrolled = census.s.read("census", s.CENSUS)
    for r in census.s.rows(enrolled, census.FIT):
        yield r["story"], (q["input_text"] for q in r["questions"])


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
