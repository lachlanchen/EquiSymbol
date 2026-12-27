"""Admit logic pages before teacher or student inference. Test answers stay separate."""

from collections import Counter, defaultdict
from itertools import chain
from research.branch_reading import reserve as prior
from research.branch_reading.reserve import forms, panels, source, seen, draw
from research.whole_intervals.reserve import chunks
from . import study as a, sources
from .study import c, s, b, w


def raw(path):
    for j, line in enumerate(path.read_bytes().splitlines()):
        r = c.orjson.loads(line)
        fields = list(map(forms.surface, [r["text"], r["question"], *r["options"]]))
        yield j, fields, r["answer"]


def history(files):
    ledger = s.load("panels", w.SPLIT[0])
    pages = list(c.consume(panels.ORDER, ledger["record"]))
    assert Counter(x["corpus"] for x in pages) == panels.SIZES
    for p in pages:
        for q in p["queries"]:
            yield seen.normal(p["passage"]), seen.normal(q)
    for split in ("dev", "test"):
        for _, _, fields, _ in prior.records(split):
            yield seen.normal(fields[0]), seen.normal(fields[1])
    yield from earlier(files["dev"])


def earlier(path):
    for _, fields, _ in raw(path):
        yield seen.normal(fields[0]), seen.normal(fields[1])


def index(rows, targets):
    """Store windows that could match, even for unrelated older training series."""
    windows = set(chain.from_iterable(map(chunks, targets)))
    passages = set()
    queries = set()
    matches = set()
    for p, q in rows:
        queries.add(q)
        if p in passages:
            continue
        passages.add(p)
        matches.update(x for x in chunks(p) if x in windows)
    return passages, queries, matches


def admit(split, path, d, exclusion, guard, query_report):
    pages, questions, windows = exclusion
    used = set()
    for j, fields, answer in raw(path):
        d["official"] += 1
        p, q, *options = fields
        np, nq = map(seen.normal, (p, q))
        if (np, nq) in used:
            d["duplicate"] += 1
            continue
        used.add((np, nq))
        if np in pages:
            d["excluded_page"] += 1
            continue
        if any(win in windows for win in chunks(np)):
            d["excluded_window"] += 1
            continue
        if (
            not np
            or not nq
            or len(options) != 4
            or not isinstance(answer, int)
            or isinstance(answer, bool)
            or not 0 <= answer < 4
            or not all(map(seen.normal, options))
            or len(set(map(seen.normal, options))) != 4
        ):
            d["invalid"] += 1
            continue
        if not forms.eligible_text(fields):
            d["layout"] += 1
            continue
        r = prior.identity("logic-" + split, j, 0, p)
        if guard.rejects(dict(p=p, key=r["id"], group="logic-" + split)) or any(
            guard.overlaps(x) for x in fields[1:]
        ):
            d["reserved"] += 1
            continue
        try:
            forms.printable(fields)
            # Exercise both complete layouts, including band height.
            for face in range(2):
                forms.print_page(fields, face)
        except ValueError:
            d["type"] += 1
            continue
        d["admitted"] += 1
        query_report[nq in questions] += 1
        yield r | dict(ordinal=j, fields=fields), answer


def main():
    files = {k: sources.fetch(k)[0] for k in sources.OBJECTS}
    t, bound = a.begin(
        "roster",
        a.R / "sources.py",
        a.R / "reserve.py",
        b.R / "reserve.py",
        w.R / "reserve.py",
        w.path("roster"),
        prior.prior.FILE,
        s.file("panels"),
        panels.ORDER,
        s.R / "panels.py",
        "research/novel_pages/reserve.py",
        seen.GATE,
        "research/unseen_exams/source.py",
        "research/twin_print/draw.py",
        b.S / "forms.py",
        c.check(draw.FONT, draw.DIGEST),
        *files.values(),
        *(
            source.source(k + "-" + f)
            for k in prior.ARTICLES
            for f in ("dev", "test", "train")
        ),
    )
    old = w.read(
        "roster", "c0888e633abb4daac18448261b705c2abc8d261c964adba851e19f6aa2312589"
    )
    counts = defaultdict(Counter)
    guard = seen.guard()
    common = list(history(files))
    query = {}
    reports = {}
    admitted = {}
    for split, opposite in [("train", "test"), ("test", "train")]:
        targets = {p for p, _ in earlier(files[split])}
        historical = chain(
            common,
            earlier(files[opposite]),
            prior.training(old) if split == "test" else (),
        )
        exclusion = index(historical, targets)
        n = Counter()
        rows = list(admit(split, files[split], counts[split], exclusion, guard, n))
        assert (
            len(rows) == counts[split]["admitted"] == len(set(r["id"] for r, _ in rows))
        )
        assert sum(counts[split].values()) == 2 * counts[split]["official"]
        query[split] = dict(
            earlier_or_opposite=n[True],
            fresh=n[False],
            stems=len({seen.normal(r["fields"][1]) for r, _ in rows}),
        )
        reports[split] = len({r["doc"] for r, _ in rows})
        admitted[split] = rows
        print(split, counts[split], reports[split], flush=True)
        del exclusion
    train = [r | dict(index=i) for r, i in admitted["train"]]
    inputs = [r for r, _ in admitted["test"]]
    private = [dict(id=r["id"], doc=r["doc"], index=i) for r, i in admitted["test"]]
    assert not {r["doc"] for r in train} & {r["doc"] for r in inputs}
    assert len(train) >= 4096 and len(inputs) >= 500
    hashes = {
        name: c.rows(a.W / name, values)
        for name, values in [
            ("train.gz", train),
            ("test.gz", inputs),
            ("private.gz", private),
        ]
    }
    a.emit(
        "roster",
        t,
        bound,
        training=len(train),
        testing=len(inputs),
        files=hashes,
        counts=counts,
        passages=reports,
        question_reuse=query,
        revision=sources.REF,
    )


if __name__ == "__main__":
    main()
