"""Prospective source-only enrollment for a short reader. No held case is sent to a model."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import re
import sys

from research.answer_transfer import sources as first
from research.reading_confirmation import reserve as basis
from research.visual_reading import reserve as old
from research.reading_transfer import corpus
from research.visual_evidence import sources as supplementary
from research.context_words import reserve as prior
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

UNIT = "4e0edf4f9316778d0fd12156fd3731725a9ddaafcd03188d97615e1bde5afe2c"
PUBLIC = Path("evidence/stream-v1/evidence-geometry/")
PRIVATE = Path(".local/stream-v1/evidence-geometry/")
OUT, X, Y = PUBLIC / "sources.json", PRIVATE / "sources.json", PRIVATE / "targets.json"
PREVIOUS = "fca628ba701c9d44e4fcb05acb21dc30b0d1144c9b284380112e2e64a9b8a550"
EDITIONS = "07abd1de5c9324f8ac53e64b9fd4f3c9101c8dc7f7a332cf16ba574ba987673f"
RULE = "d7f57a77c7f44851bbdf461fce745dc5810e7accd3eeb9c44a08d60b49d0c612"
DESIGN = "6fb142a2c2309cfbe50cdacfc7d5c90cdd2ed9622aca64d7581564cf06bd8427"
FONTS, VIEWS, norm = basis.FONTS, basis.VIEWS, basis.norm
NAMES = ("en-reddit", "en-wiki", "zh-writing", "de-writing")
CORE = NAMES[:3]
BILINGUAL = ("en-reddit", "zh-writing")
LIMIT = dict(zip(NAMES, (160, 160, 160, 80)))
KEEP = dict(zip(NAMES, (128, 128, 128, 64)))
MIN = dict(zip(NAMES, (64, 64, 64, 16)))


def horizontal(text):
    return "".join(" " if c.isspace() else c for c in text)


def script(key):
    if key not in NAMES:
        raise ValueError("Unknown set")
    return "zh" if key.startswith("zh") else "en"


def uid(key, passage):
    return sha256("\0".join(("evidence-geometry-v1", key, passage)).encode()).hexdigest()


def original(path):
    if path.suffix == ".json":
        for doc in read(path)["data"]:
            for p in doc["paragraphs"]:
                yield doc["title"], p["context"], p["qas"]
        return
    # Read the official validation release with its authors' published
    # public dataset reader. Keep all wording and images local.
    import pyarrow.parquet as pq
    from cryptography.fernet import Fernet

    card = first.SOURCE / first.PINS["card"][0]
    assert sha(card) == first.PINS["card"][2]
    constant = re.search(rb'fernet = Fernet\(b"([^"]+)"\)', card.read_bytes())
    codec = Fernet(constant[1])

    def decode(x):
        return codec.decrypt(x.encode()).decode()

    grouped = {}
    for row in pq.read_table(path, use_threads=False).to_pylist():
        given = row["answers"]
        answers = [
            dict(text=decode(a), answer_start=i)
            for a, i in zip(given["text"], given["answer_start"], strict=True)
        ]
        grouped.setdefault(decode(row["context"]), []).append(
            dict(id=row["id"], question=decode(row["question"]), answers=answers)
        )
    for page, questions in grouped.items():
        yield page, page, questions


def records(k, info):
    path = PRIVATE / "sources" / info["file"]
    if sha(path) != info["sha256"]:
        raise ValueError("Wrong edition")
    for doc, p, qs in original(path):
        if k == "en-reddit":
            assert doc == "Filtered_Reddit_Comments"
            doc = p
        yield (
            k,
            doc,
            horizontal(p),
            [
                dict(
                    id=q["id"],
                    question=horizontal(q["question"]),
                    answers=[
                        dict(text=horizontal(a["text"]), answer_start=a["answer_start"])
                        for a in q["answers"]
                    ],
                )
                for q in qs
            ],
        )


def editions():
    path = PUBLIC / "editions.json"
    if sha(path) != EDITIONS:
        raise ValueError("Original editions required")
    versions = read(path)
    assert list(versions) == list(NAMES)
    return versions


def select():
    raw = [row for k, v in editions().items() for row in records(k, v)]
    previous = [(k, d, p, q) for k in prior.NAMES for d, p, q in first.records(k)]
    overlaps, blocked, census = first.overlap(raw)
    earlier = [
        (first.inputs(old.PREVIOUS), first.uid),
        (old.inputs(basis.PREVIOUS), old.uid),
        (basis.inputs(prior.PREVIOUS), basis.uid),
        (prior.inputs(PREVIOUS), prior.uid),
    ]
    print("earlier", len(overlaps), flush=True)
    meta = corpus.verified(prior.POPULATION)
    rejected, hits = basis.course(
        [p for k, d, p, qs in raw],
        prior.earlier_requests(meta, read(supplementary.PUBLIC / "population.json")),
    )
    print("course", len(rejected), len(hits), flush=True)
    history = old.History(blocked)
    history.questions.update(rejected)
    for cohort, identify in earlier:
        basis.remember(history, previous, cohort, identify)
    fonts = {k: basis.Both(k) for k in FONTS}
    eligible = {k: [] for k in NAMES}
    counts = {k: Counter() for k in NAMES}
    for j, (k, d, p, qs) in enumerate(raw):
        c = counts[k]
        c["source"] += 1
        if not norm(d):
            c["empty_title"] += 1
        elif j in overlaps:
            c["earlier"] += 1
        elif norm(d) in history.documents:
            c["prior_document"] += 1
        elif len(norm(p)) < old.RUN:
            c["short"] += 1
        elif history.overlaps(p):
            c["prior_run"] += 1
        elif j in hits:
            c["training_run"] += 1
        elif not fonts[script(k)].supports(p):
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
            choice = first.choose(p, qs, fonts[script(k)], history.questions, c)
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
    if (
        not __debug__
        or sha(PUBLIC / "documents.md") != RULE
        or sha(PUBLIC / "protocol.md") != DESIGN
        or sha(prior.OUT) != PREVIOUS
        or sha(PUBLIC / "document-keys.md") != UNIT
    ):
        raise ValueError("Require signed prior, editions and study design")
    b = read(prior.OUT)["bindings"]
    assert b == prior.binding()
    return dict(
        rule=RULE,
        units=UNIT,
        design=DESIGN,
        editions=EDITIONS,
        sources=editions(),
        previous=PREVIOUS,
        earlier=b,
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
