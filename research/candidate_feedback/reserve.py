"""Choose whole public development panels before training any new method."""

from collections import Counter, defaultdict
from itertools import chain
from hashlib import sha1
from urllib.request import urlopen
import os

from research.branch_reading import reserve as src
from research.branch_reading.reserve import seen, prior, panels, forms, source, draw
from . import study as a
from .study import c, s, b, old

LOGI_JOURNAL = "6b85c9fc3e9de92c6f158e41b292337ef8a70ad9"
LOGI_BLOB = "b79bc52ac4c9df5131116b03a8a3f5c10d8e769a"


def download():
    os.umask(0o077)
    a.W.mkdir(mode=0o700, parents=True, exist_ok=True)
    loc = a.W / "dev_zh.txt"
    if not loc.exists():
        raw = urlopen(
            f"https://raw.githubusercontent.com/csitfun/LogiQA2.0_Chinese/{LOGI_JOURNAL}/dev_zh.txt",
            timeout=60,
        ).read()
        assert c.digest(raw) == a.LOGI
        with loc.open("xb") as stream:
            stream.write(raw)
    raw = c.check(loc, a.LOGI).read_bytes()
    assert sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == LOGI_BLOB
    return loc


def sources(loc):
    for name, x, fields, answer in src.records("dev"):
        yield name, x, fields, answer
    for j, raw in enumerate(loc.read_bytes().splitlines()):
        row = c.orjson.loads(raw)
        p, q, *answers = list(
            map(forms.surface, [row["text"], row["question"], *row["options"]])
        )
        assert len(answers) == 4 and 0 <= row["answer"] < len(answers)
        yield (
            "logic-dev",
            src.identity("logic-dev", j, 0, p),
            [p, q, *answers],
            answers[row["answer"]],
        )


def exclude(loc):
    old_roster = old.read(
        "roster", "c0888e633abb4daac18448261b705c2abc8d261c964adba851e19f6aa2312589"
    )
    panel = s.load("panels", old.SPLIT[0])
    prior_rows = [
        r for r in c.consume(panels.ORDER, panel["record"]) if r["corpus"] == "exams"
    ]
    pp = {seen.normal(r["passage"]) for r in prior_rows}
    pq = {seen.normal(q) for r in prior_rows for q in r["queries"]}
    proposed = {seen.normal(fields[0]) for _, _, fields, _ in sources(loc)}
    windows = set(chain.from_iterable(prior.chunks(p) for p in proposed))
    errors = []
    for tag, relative in (
        ("training", src.training(old_roster)),
        (
            "test",
            (
                (seen.normal(f[0]), seen.normal(f[1]))
                for _, _, f, _ in src.records("test")
            ),
        ),
    ):
        texts = set()
        questions = set()
        hits = set()
        for p, q in relative:
            questions.add(q)
            if p in texts:
                continue
            texts.add(p)
            for win in prior.chunks(p):
                if win in windows:
                    hits.add(win)
        errors.append((tag, texts.intersection(proposed), questions, hits))

    def check(p, q):
        if p in pp or q in pq:
            return "old_exam"
        for label, passages, qs, wins in errors:
            if p in passages:
                return label + "_passage"
            if q in qs:
                return label + "_question"
            if any(x in wins for x in prior.chunks(p)):
                return label + "_window"
        return None

    return check


def clock(records):
    selected = []
    for letter in ("d", "m"):
        docs = {}
        for x in records:
            if x["genre"] == letter:
                docs.setdefault(x["doc"], x["id"])
        if len(docs) < 64:
            return []
        selected.extend(
            docs[z] for z in sorted(docs, key=lambda k: c.digest("cost-53/" + k))[:64]
        )
    return selected


def main():
    loc = download()
    start, bindings = a.begin(
        "roster",
        a.R / "reserve.py",
        b.R / "reserve.py",
        b.path("recount"),
        b.path("course"),
        b.S / "forms.py",
        old.path("roster"),
        prior.FILE,
        old.R / "reserve.py",
        s.R / "panels.py",
        s.file("panels"),
        panels.ORDER,
        "research/novel_pages/reserve.py",
        "research/unseen_exams/source.py",
        loc,
        "research/twin_print/draw.py",
        c.check(draw.FONT, draw.DIGEST),
        *(
            source.source(k + "-" + f)
            for k in src.ARTICLES
            for f in ("train", "test", "dev")
        ),
    )
    course, full, shared = a.previous()
    assert full["course"] == shared["course"] == a.COURSE and course["images"] == 19714
    block = exclude(loc)
    counts = defaultdict(Counter)
    questions = []
    targets = []
    seen_before = set()
    for key, row, fields, answer in sources(loc):
        d = counts[key]
        d["official"] += 1
        p, q, *choices = fields
        u, v = seen.normal(p), seen.normal(q)
        if (u, v) in seen_before:
            d["duplicate"] += 1
            continue
        seen_before.add((u, v))
        error = block(u, v)
        if error:
            d[error] += 1
            continue
        if (
            not u
            or not v
            or any(not seen.normal(x) for x in choices)
            or choices.count(answer) != 1
            or len(set(map(seen.normal, choices))) != len(choices)
        ):
            d["ambiguous"] += 1
            continue
        if not forms.eligible_text(fields):
            d["layout"] += 1
            continue
        try:
            forms.printable(fields)
        except ValueError:
            d["type"] += 1
            continue
        d["admitted"] += 1
        questions.append(row | dict(fields=fields))
        targets.append(dict(id=row["id"], doc=row["doc"], index=choices.index(answer)))
    assert len(set(r["id"] for r in questions)) == len(questions)
    assert all(d["official"] * 2 == sum(d.values()) for d in counts.values())
    assert all("index" not in r for r in questions)
    files = {}
    for name, rows in (("questions", questions), ("private", targets)):
        path = a.W / (name + ".gz")
        files[path.name] = c.rows(path, rows)
        assert list(c.consume(path, files[path.name])) == rows
    schedule = clock(questions)
    docs = {
        g: len({r["doc"] for r in questions if r["genre"] == g})
        for g in ("d", "m", "logic")
    }
    print(dict(counts), docs, flush=True)
    a.emit(
        "roster",
        start,
        bindings,
        counts=dict(counts),
        questions=len(questions),
        files=files,
        documents=docs,
        enough=all(counts[g + "-dev"]["admitted"] >= 256 for g in ("d", "m")),
        logic=counts["logic-dev"]["admitted"] >= 100,
        clock=c.digest(c.orjson.dumps(schedule)),
        training=a.COURSE,
        prior=a.PREVIOUS,
        source=dict(commit=LOGI_JOURNAL, blob=LOGI_BLOB, sha256=a.LOGI),
    )


if __name__ == "__main__":
    main()
