"""Address the complete public split once. Write no gold index to evaluation inputs."""

from collections import Counter, defaultdict
from itertools import chain
from research.ink_span import panels
from research.whole_intervals import reserve as prior
from research.novel_pages import reserve as seen
from research.twin_print import draw
from equisymbol.branches import forms
from . import study as b
from .study import c, s, source, old

ARTICLES = ("d", "m")


def identity(k, j, i, passage):
    return dict(
        id=c.digest(f"option-52/{k}/{j}/{i}"),
        doc=c.digest("page/" + seen.normal(passage)),
        genre=k.split("-")[0],
    )


def records(section):
    for d in ARTICLES:
        name = d + "-" + section
        for j, (parts, questions, _) in enumerate(source.corpus(name)):
            p = forms.surface(" ".join(parts))
            for i, item in enumerate(questions):
                q = forms.surface(item["question"])
                choices = list(map(forms.surface, item["choice"]))
                key = identity(name, j, i, p)
                yield name, key, [p, q, *choices], forms.surface(item["answer"])


def training(record):
    for _, _, fields, _ in records("train"):
        yield list(map(seen.normal, fields[:2]))
    for row in c.consume(prior.FILE, record["files"][prior.FILE.name]):
        yield seen.normal(row["p"]), seen.normal(row["q"])


def blocklist(meta, oldroster):
    # Only compare against windows that actually occur on a test page.
    previous = [
        r for r in c.consume(panels.ORDER, meta["record"]) if r["corpus"] == "exams"
    ]
    assert len(previous) == panels.SIZES["exams"]
    pp = {seen.normal(r["passage"]) for r in previous}
    pq = {seen.normal(q) for r in previous for q in r["queries"]}
    test = {seen.normal(row[0]) for _, _, row, _ in records("test")}
    windows = set(chain.from_iterable(map(prior.chunks, test)))
    questions = set()
    hits = set()
    prior_p = set()
    scanned = set()
    for p, q in training(oldroster):
        questions.add(q)
        if p in scanned:
            continue
        scanned.add(p)
        if p in test:
            prior_p.add(p)
        hits.update(win for win in prior.chunks(p) if win in windows)

    def reasons(p, q):
        if p in pp or q in pq:
            return "older_exam"
        if p in prior_p:
            return "trained_passage"
        if q in questions:
            return "trained_question"
        if any(win in hits for win in prior.chunks(p)):
            return "trained_window"
        return None

    return reasons


def admit(split, gate, blocked, counts):
    used = set()
    for name, row, fields, answer in records(split):
        p, q, *choices = fields
        np, nq = seen.normal(p), seen.normal(q)
        d = counts[name]
        d["official"] += 1
        if (np, nq) in used:
            d["duplicate"] += 1
            continue
        used.add((np, nq))
        bad = blocked(np, nq) if split == "test" else None
        if bad:
            d[bad] += 1
            continue
        if (
            not np
            or not nq
            or any(not seen.normal(x) for x in choices)
            or choices.count(answer) != 1
            or len(set(map(seen.normal, choices))) != len(choices)
        ):
            d["ambiguous"] += 1
            continue
        if not forms.eligible_text(fields):
            d["layout"] += 1
            continue
        if split == "train" and (
            gate.rejects(dict(p=p, key=row["id"], group=name))
            or any(gate.overlaps(x) for x in fields[1:])
        ):
            d["reserved"] += 1
            continue
        try:
            forms.printable(fields)
        except ValueError:
            d["type"] += 1
            continue
        d["admitted"] += 1
        yield row | dict(fields=fields), choices.index(answer)


def clock_ids(inputs):
    out = []
    for letter in ARTICLES:
        docs = {}
        for row in inputs:
            if row["genre"] == letter:
                docs.setdefault(row["doc"], row["id"])
        assert len(docs) >= 64
        for k in sorted(docs, key=lambda k: c.digest("cost-52/" + k))[:64]:
            out.append(docs[k])
    return out


def main():
    t, bound = b.begin(
        "roster",
        old.path("roster"),
        b.R / "reserve.py",
        b.S / "forms.py",
        prior.FILE,
        old.R / "reserve.py",
        s.R / "panels.py",
        s.file("panels"),
        panels.ORDER,
        "research/novel_pages/reserve.py",
        seen.GATE,
        "research/unseen_exams/source.py",
        "research/twin_print/draw.py",
        c.check(draw.FONT, draw.DIGEST),
        *(source.source(k + "-" + f) for k in ARTICLES for f in ("train", "test")),
    )
    archive = old.read(
        "roster", "c0888e633abb4daac18448261b705c2abc8d261c964adba851e19f6aa2312589"
    )
    block = blocklist(s.load("panels", old.SPLIT[0]), archive)
    counts = defaultdict(Counter)
    gate = seen.guard()
    train = [r | dict(index=v) for r, v in admit("train", gate, block, counts)]
    inputs = []
    gold = []
    for r, v in admit("test", gate, block, counts):
        inputs.append(r)
        gold.append(dict(id=r["id"], doc=r["doc"], index=v))
    assert len({r["id"] for r in inputs + train}) == len(inputs) + len(train)
    assert not set(a["doc"] for a in inputs).intersection(a["doc"] for a in train)
    assert all(v["official"] * 2 == sum(v.values()) for v in counts.values())
    assert all("index" not in r for r in inputs)
    files = {}
    for tag, data in (("train", train), ("questions", inputs), ("private", gold)):
        f = b.W / (tag + ".gz")
        files[f.name] = c.rows(f, data)
        assert list(c.consume(f, files[f.name])) == data
    timing = clock_ids(inputs)
    print(dict(counts), flush=True)
    b.emit(
        "roster",
        t,
        bound,
        counts=dict(counts),
        files=files,
        training=len(train),
        requests=len(inputs),
        enough=all(counts[k + "-test"]["admitted"] >= 256 for k in ARTICLES),
        groups=len({r["doc"] for r in inputs}),
        documents={
            g: len({r["doc"] for r in inputs if r["genre"] == g}) for g in ARTICLES
        },
        clock=c.digest(c.orjson.dumps(timing)),
        prior=old.SPLIT[0],
    )


if __name__ == "__main__":
    main()
