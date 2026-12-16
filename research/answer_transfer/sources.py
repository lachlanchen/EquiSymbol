"""Select unfamiliar questions once, publish aggregates, isolate unaltered publisher data."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
import sys
from time import perf_counter
from urllib.request import urlopen

from research.stream_legend import sha, read, write
from research import reserve_external_drawing as old
from research.emit_stream_inline import cpu, receipt
from .printer import Typesetter, FONTS


PUBLIC = Path("evidence/stream-v1/answer-prediction/transfer")
PRIVATE = Path(".local/stream-v1/answer-prediction/transfer")
OUT = PUBLIC / "sources.json"
SOURCE = PRIVATE / "source"
X = PRIVATE / "inputs.json"
Y = PRIVATE / "targets.json"
PROTOCOL = "793f6096fd3ef0aaf4056aead14363f99dac399b052f0a5231d43d20ec23327c"
GEOMETRY = "bcd4b7c69a469bb2b3da41a27e8838e122939920438902249667a7d50c8f742a"
LIMIT = 64
EN = "https://raw.githubusercontent.com/modestyachts/squadshifts-website/077771091a3993f5310cabc98f24a41d067c36cf/datasets/"
ZH = "https://huggingface.co/datasets/UKPLab/m2qa/"
TAG = "d1ea25a7bc1e145759b5bf0b9e605c1a4fa6e2c0/"
PINS = {
    "en-news": (
        "en-nyt.json",
        EN + "nyt_v1.0.json",
        "fd55ae252cc735a695fab4473d4cd605b154183ac3b3eb63068f53cfc86f36d6",
    ),
    "en-reviews": (
        "en-amazon_reviews.json",
        EN + "amazon_reviews_v1.0.json",
        "9db7bdee84a91f0fb80b9e74f365042fbbb217cb8e0a7e73bb071245472589b6",
    ),
    "zh-news": (
        "zh-news.parquet",
        ZH + "resolve/" + TAG + "m2qa.chinese.news/validation-00000-of-00001.parquet",
        "a22ac1772da7774f991a7af784d0bab394e6d27602731f2415e0806e2ba1386c",
    ),
    "zh-reviews": (
        "zh-product_reviews.parquet",
        ZH + "resolve/" + TAG + "m2qa.chinese.product_reviews/validation-00000-of-00001.parquet",
        "a08c9ae9215a5a5bcee7f9ec9c1280c7e0c7bef0e0f79ea35a3ed3a65441b483",
    ),
    "card": (
        "m2qa.md",
        ZH + "raw/" + TAG + "README.md",
        "792a9d137b9a169d9a1129fc5d22829710065b7ce639a17190c3268236906cd1",
    ),
}
COLLECTIONS = tuple(PINS)[:4]
FILES = (
    "research/answer_transfer/sources.py",
    "research/answer_transfer/printer.py",
    "research/reserve_external_drawing.py",
    "research/stream_held.py",
)


def originals(download=False):
    for name, url, pin in PINS.values():
        p = SOURCE / name
        if download and not p.exists():
            p.parent.mkdir(exist_ok=True, parents=True)
            with urlopen(url, timeout=90) as reply:
                data = reply.read()
            if sha256(data).hexdigest() != pin:
                raise ValueError("Different edition")
            with p.open("xb") as output:
                output.write(data)
        assert sha(p) == pin


def bindings():
    assert sha(PUBLIC / "protocol.md") == PROTOCOL and sha(PUBLIC / "geometry.md") == GEOMETRY
    return dict(
        plan=PROTOCOL,
        geometry=GEOMETRY,
        fonts={k: v[2] for k, v in FONTS.items()},
        code={k: sha(k) for k in FILES},
        originals={k: dict(url=url, sha256=pin) for k, (_, url, pin) in PINS.items()},
    )


def uid(key, context):
    return sha256("\0".join(("visual-news-and-reviews-v1", key, context)).encode()).hexdigest()


def records(key):
    path = SOURCE / PINS[key][0]
    if key.startswith("en"):
        for doc in read(path)["data"]:
            for p in doc["paragraphs"]:
                yield doc["title"], p["context"], p["qas"]
        return
    # Use the authors' public validation format exactly as specified in the
    # pinned Hugging Face dataset card. Keep decoded examples local.
    import pyarrow.parquet as pq
    from cryptography.fernet import Fernet

    constant = re.search(rb'fernet = Fernet\(b"([^"]+)"\)', (SOURCE / PINS["card"][0]).read_bytes())
    codec = Fernet(constant[1])

    def decode(value):
        return codec.decrypt(value.encode()).decode()

    pages = {}
    for row in pq.read_table(path, use_threads=False).to_pylist():
        answers = [
            dict(text=decode(text), answer_start=i)
            for text, i in zip(row["answers"]["text"], row["answers"]["answer_start"], strict=True)
        ]
        passage = decode(row["context"])
        pages.setdefault(passage, []).append(
            dict(question=decode(row["question"]), id=row["id"], answers=answers)
        )
    for s, qs in pages.items():
        yield s, s, qs


def sites(page, answers):
    result = set()
    for r in answers:
        word = r["text"]
        if not word.strip() or len(word) > 96:
            continue
        i = page.find(word)
        while i != -1:
            result.add((i, i + len(word)))
            i = page.find(word, i + 1)
    return sorted(result)


def choose(page, qa, typesetter, blocked, counts):
    candidates = []
    for q in qa:
        question = q["question"]
        valid = sites(page, q["answers"])
        if not valid:
            counts["not_extractable"] += 1
        elif len(page) + len(question) > 960:
            counts["too_long"] += 1
        elif not typesetter.supports(question):
            counts["question_print"] += 1
        elif old.norm(question) in blocked:
            counts["previous_question"] += 1
        else:
            candidates.append((q, valid))
    for (a, first), (b, second) in combinations(candidates, 2):
        if old.norm(a["question"]) == old.norm(b["question"]):
            continue
        if {page[i:j] for i, j in first} & {page[i:j] for i, j in second}:
            continue
        if any(i < y and x < j for i, j in first for x, y in second):
            continue
        return (a, b), (first, second)


def overlap(pages):
    assert all(sha(k) == v for k, v in old.SOURCES.items())
    hits, blocked, census, _ = old.filter_history([dict(text=p) for k, d, p, q in pages])
    return hits, blocked, census


def select():
    raw = [(key, d, p, qa) for key in COLLECTIONS for d, p, qa in records(key)]
    overlaps, blocked, census = overlap(raw)
    print("source counts", len(raw), census, flush=True)
    fonts = {key: Typesetter(key) for key in FONTS}
    accepted = set()
    counts = {key: Counter() for key in COLLECTIONS}
    candidates = {key: [] for key in COLLECTIONS}
    for n, (key, doc, p, qs) in enumerate(raw):
        c = counts[key]
        c["contexts"] += 1
        c["questions"] += len(qs)
        f = fonts[key[:2]]
        if n in overlaps:
            c["prior_passage"] += 1
        elif not f.supports(p):
            c["passage_print"] += 1
        elif not (pair := choose(p, qs, f, blocked, c)):
            c["no_pair"] += 1
        else:
            c["eligible"] += 1
            candidates[key].append((uid(key, p), doc, p, pair))
    x = []
    y = []
    for key in COLLECTIONS:
        c = counts[key]
        documents = set()
        c["eligible_documents"] = len({row[1] for row in candidates[key]})
        for identity, doc, s, (questions, targets) in sorted(candidates[key], key=lambda x: x[0]):
            if doc in documents or old.norm(s) in accepted:
                continue
            documents.add(doc)
            accepted.add(old.norm(s))
            x.append(dict(key=key, id=identity, passage=s, questions=[q["question"] for q in questions]))
            y.append(dict(key=key, id=identity, ids=[q["id"] for q in questions], targets=targets))
            c["enrolled"] += 1
            if c["enrolled"] == LIMIT:
                break
    assert len({r["id"] for r in x}) == len(x) == len(y)
    return x, y, census, {k: dict(v) for k, v in counts.items()}


def inputs(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Source signature required")
    manifest = read(OUT)
    assert manifest["bindings"] == bindings() and sha(X) == manifest["inputs"]
    x = read(X)
    assert len(x) == manifest["pairs"] and all(row["id"] == uid(row["key"], row["passage"]) for row in x)
    return x


def main(protocol):
    start = perf_counter()
    c = cpu()
    if not __debug__ or protocol != PROTOCOL or any(p.exists() for p in (X, Y, OUT)):
        raise ValueError("Need a new signed reservation")
    originals(True)
    b = bindings()
    x, y, census, counts = select()
    write(X, x)
    write(Y, y)
    assert inputs_are_closed(x, y)
    write(
        OUT,
        dict(
            bindings=b,
            counts=counts,
            prior=census,
            prior_pins={p.name: v for p, v in old.SOURCES.items()},
            inputs=sha(X),
            targets=sha(Y),
            pairs=len(x),
            qualified=all(v.get("enrolled", 0) >= 16 for v in counts.values()),
            cost=receipt(c, start),
        ),
    )
    print({k: v.get("enrolled", 0) for k, v in counts.items()}, sha(OUT), flush=True)


def inputs_are_closed(x, y):
    return all(
        row["id"] == answer["id"]
        and len(row["questions"]) == 2
        and "targets" not in row
        and len(answer["targets"]) == 2
        and all(answer["targets"])
        for row, answer in zip(x, y, strict=True)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
