"""Exclude previously printed and trained pages, including unused reserves."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

from research.answer_transfer import sources as first
from research.reading_confirmation import reserve as basis
from research.visual_reading import reserve as old
from research.reading_transfer import corpus
from research.visual_evidence import sources as supplementary
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/context-words/")
PRIVATE = Path(".local/stream-v1/context-words/")
OUT, X, Y = PUBLIC / "sources.json", PRIVATE / "sources.json", PRIVATE / "targets.json"
PREVIOUS = "0d355be4fb1de43132ba1b929b3d9ec0bc5ab9e5b74eb3f0d838669d6489c759"
ABSENCE = "56ee7ed383e10c0a12b6befcdd6c2143c2e535b8a9d07be3d7e840d7f0dba9ce"
RULE = "841aff60f0494c573a584f9f2847ad8416dd39e40befd722fda5357f6a99954f"
DESIGN = "788104ac563c438a704e914431c7376f72fe210bb8f1ab81a6a1722e6eb2acbc"
FONTS, VIEWS, NAMES, norm, POPULATION = (
    basis.FONTS,
    basis.VIEWS,
    basis.NAMES,
    basis.norm,
    basis.POPULATION,
)
printer = basis.printer
LIMIT = {k: 208 if k.startswith("en-") else 32 for k in NAMES}
KEEP = {k: 192 if k.startswith("en-") else 24 for k in NAMES}
MIN = {k: 96 if k.startswith("en-") else 16 for k in NAMES}


def uid(key, passage):
    return sha256("\0".join(("context-words-v1", key, passage)).encode()).hexdigest()


def earlier_requests(training, extra):
    yield from load_rows(corpus.ROWS, training["private"][corpus.ROWS.name])
    for file in ("train.rows.gz", "calibration.rows.gz", "dev.sources.gz"):
        yield from load_rows(supplementary.PRIVATE / file, extra["private"][file])


def select():
    raw = [(k, d, p, qa) for k in NAMES for d, p, qa in first.records(k)]
    overlaps, blocked, census = first.overlap(raw)
    earlier = [
        (first.inputs(old.PREVIOUS), first.uid),
        (old.inputs(basis.PREVIOUS), old.uid),
        (basis.inputs(PREVIOUS), basis.uid),
    ]
    print("earlier", len(overlaps), flush=True)
    meta = corpus.verified(POPULATION)
    rejected, hits = basis.course(
        [p for k, d, p, qs in raw],
        earlier_requests(meta, read(supplementary.PUBLIC / "population.json")),
    )
    print("course", len(rejected), len(hits), flush=True)
    history = old.History(blocked)
    history.questions.update(rejected)
    for cohort, identify in earlier:
        basis.remember(history, raw, cohort, identify)
    fonts = {k: basis.Both(k) for k in FONTS}
    eligible = {k: [] for k in NAMES}
    counts = {k: Counter() for k in NAMES}
    for j, (k, d, p, qs) in enumerate(raw):
        c = counts[k]
        c["source"] += 1
        if j in overlaps:
            c["earlier"] += 1
        elif norm(d) in history.documents:
            c["prior_document"] += 1
        elif len(norm(p)) < old.RUN:
            c["short"] += 1
        elif history.overlaps(p):
            c["prior_run"] += 1
        elif j in hits:
            c["training_run"] += 1
        elif not fonts[k[:2]].supports(p):
            c["unsupported"] += 1
        else:
            eligible[k].append((uid(k, p), d, p, qs))
    x, y = [], []
    for k, rows in eligible.items():
        c = counts[k]
        c["eligible"] = len(rows)
        for u, d, p, qs in sorted(rows, key=lambda row: row[0]):
            c["visited"] += 1
            if norm(d) in history.documents or history.overlaps(p):
                c["overlap"] += 1
                continue
            choice = first.choose(p, qs, fonts[k[:2]], history.questions, c)
            if not choice:
                c["unpaired"] += 1
                continue
            questions, spans = choice
            texts = [q["question"] for q in questions]
            assert all(norm(q) not in history.questions for q in texts)
            x.append(dict(key=k, id=u, passage=p, questions=texts))
            y.append(dict(key=k, id=u, ids=[q["id"] for q in questions], targets=spans))
            history.remember(d, p, texts)
            c["enrolled"] += 1
            if c["enrolled"] == LIMIT[k]:
                break
    return (
        x,
        y,
        counts,
        dict(
            census=census,
            earlier_printed=[len(r) for r, _ in earlier],
            training_questions=len(rejected),
            training_hits=len(hits),
        ),
    )


def verify(x):
    assert len({norm(q) for d in x for q in d["questions"]}) == len(x) * 2
    assert len({d["id"] for d in x}) == len(x)
    assert all(
        set(d) == {"id", "key", "passage", "questions"}
        and d["key"] in NAMES
        and d["id"] == uid(d["key"], d["passage"])
        and len(d["questions"]) == 2
        for d in x
    )
    assert [d["id"] for d in x] == [
        u for k in NAMES for u in sorted(d["id"] for d in x if d["key"] == k)[: LIMIT[k]]
    ]
    assert all(len(d["passage"]) + len(q) <= 960 for d in x for q in d["questions"])


def binding():
    if not __debug__ or (
        sha(PUBLIC / "fresh.md") != RULE
        or sha(PUBLIC / "protocol.md") != DESIGN
        or sha(basis.OUT) != PREVIOUS
        or sha(supplementary.PUBLIC / "population.json") != ABSENCE
        or sha(corpus.OUT) != POPULATION
    ):
        raise ValueError("Require prior source digests")
    earlier = read(basis.OUT)["bindings"]
    assert earlier == basis.binding()
    return dict(
        rule=RULE,
        design=DESIGN,
        previous=PREVIOUS,
        training=POPULATION,
        absence=ABSENCE,
        earlier=earlier,
        code=sha(__file__),
        limits=LIMIT,
        kept=KEEP,
        minimum=MIN,
    )


def inputs(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Bad source pin")
    r = read(OUT)
    assert r["bindings"] == binding() and r["inputs"] == sha(X)
    x = read(X)
    verify(x)
    return x


def main(rule):
    t = perf_counter()
    root = cpu()
    if rule != RULE or any(p.exists() for p in (OUT, X, Y)):
        raise ValueError("Require signed new selection")
    first.originals()
    b = binding()
    x, y, counts, prior = select()
    assert first.inputs_are_closed(x, y)
    verify(x)
    write(X, x)
    write(Y, y)
    write(
        OUT,
        dict(
            bindings=b,
            counts=counts,
            prior=prior,
            passages=len(x),
            questions=2 * len(x),
            inputs=sha(X),
            targets=sha(Y),
            addresses=[r["id"] for r in x],
            cost=receipt(root, t),
        ),
    )
    print({k: c["enrolled"] for k, c in counts.items()}, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
