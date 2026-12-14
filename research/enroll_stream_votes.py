"""Form independent DuReader Robust components and preserve their original visual coordinates."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import sys
import tarfile

from radial.stream_folio import Folio
from radial.stream_shaping import Shaper, UnavailableOutline, versions
from research import reserve_stream_glance as paper
from research import enroll_stream_parallel as twin
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/page-encoder/intervals/")
HERE = Path(".local/stream-v1/page-encoder/intervals/")
RAW = Path(".local/native-glyph-v1/grounded-reading-sources/")
ENROLL = PUBLIC / "sources.json"
BASE = HERE / "sources"
FILES = ("questions.gz", "images.zip", "targets.gz")
PLAN = "1030f42f4b51b31f84489fba9183d6681b4569bb90c19876d5b22178a7f08b6e"
SOURCE = "5fdcc1ed12505dcaf24ee8e81ce2a5bf56f2e5a95b940126b50fb1617e649b48"
DATA = {
    "dureader.tar.gz": "058e5320f762aaeff6b39008c412a83e0d1f66845f38f930c5cf104564a51b2d",
    "dureader-dev.json": "eda029d96334a413a5b58d003b318cb84a8a81ce09280de7f9ea82b1c4999006",
    "dureader-train.json": "137e65191e2f0895d0b3ae8a2af2387b2aa2342642476a616287e150740016ce",
}
CODES = (
    "research/enroll_stream_votes.py",
    "research/enroll_stream_parallel.py",
    "research/reserve_stream_glance.py",
    "research/reserve_stream_shaped.py",
    "research/stream_held.py",
    "radial/stream_shaping.py",
    "radial/stream_folio.py",
    "research/stream_exam_kit.py",
    "research/stream_legend.py",
)
norm = twin.held.norm


def bind():
    if not __debug__ or sha(PUBLIC / "protocol.md") != PLAN or sha(PUBLIC / "source-plan.md") != SOURCE:
        raise ValueError("Require the original enrolment rules")
    assert {f: sha(RAW / f) for f in DATA} == DATA
    with tarfile.open(RAW / "dureader.tar.gz", "r:gz") as archive:
        for k in ("train", "dev"):
            blob = archive.extractfile(f"dureader_robust-data/{k}.json").read()
            assert sha256(blob).hexdigest() == DATA[f"dureader-{k}.json"]
    return dict(
        plan=PLAN,
        source=SOURCE,
        data=DATA,
        files={f: sha(f) for f in CODES},
        fonts=versions(),
        guard=twin.GUARD,
    )


def raw():
    return read(RAW / "dureader-dev.json")["data"]


def windows(s):
    for j in range(len(s) - 63):
        yield s[j : j + 64]


def census(docs):
    """One owner for every shared attribute, even on rows too long to display."""
    parents = []
    rows = []

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first = {}

    def remember(i, label, v):
        if v == "" or v is None:
            return
        j = first.setdefault((label, v), i)
        a, b = root(i), root(j)
        if a != b:
            parents[max(a, b)] = min(a, b)

    for d, doc in enumerate(docs):
        for p, paragraph in enumerate(doc["paragraphs"]):
            s = norm(paragraph["context"])
            for q, qa in enumerate(paragraph["qas"]):
                i = len(parents)
                parents.append(i)
                rows.append((d, p, q))
                remember(i, "doc", d)
                remember(i, "id", qa.get("id"))
                remember(i, "question", norm(qa["question"]))
                remember(i, "whole", s)
                if q == 0:
                    for segment in windows(s):
                        remember(i, "run", segment)
    return [(root(i), *r) for i, r in enumerate(rows)]


def sites(p, answers):
    valid = {}
    original = 0
    missing = 0
    for a in answers:
        term = a["text"]
        if not term:
            continue
        at = a["answer_start"]
        if isinstance(at, int) and at >= 0 and p.text[at : at + len(term)] == term:
            original += 1
        else:
            missing += 1
        bounds = paper.foreign.occurrences(p, term)
        for lo, hi in bounds:
            assert 0 <= lo < hi <= len(p.cells) and hi - lo <= 96
            key = p.cells.take(range(lo, hi)).fingerprint
            assert valid.setdefault((lo, hi), key) == key
    return [[int(a), int(b), value] for (a, b), value in sorted(valid.items())], original, missing


def prepare(docs):
    guard, _ = twin.protected()
    artist = Shaper()
    book = paper.Palette()
    selected = set()
    counters = Counter()
    sources = []
    targets = []
    seen = set()
    series = census(docs)
    for i, (group, d, u, v) in enumerate(series):
        paragraph = docs[d]["paragraphs"][u]
        qa = paragraph["qas"][v]
        q, p = qa["question"], paragraph["context"]
        if not norm(q) or not norm(p):
            counters["empty"] += 1
            continue
        if guard.overlaps(p) or guard.overlaps(q):
            counters["protected"] += 1
            continue
        try:
            request, page = artist(q), artist(p)
        except UnavailableOutline:
            counters["outline"] += 1
            continue
        except ValueError:
            counters["rendering"] += 1
            continue
        if not len(request.cells) or not len(page.cells) or len(request.cells) + len(page.cells) > 960:
            counters["length"] += 1
            continue
        labels, ok, bad = sites(page, qa["answers"])
        if not labels:
            counters["no_location"] += 1
            continue
        if group in selected:
            counters["shared_component"] += 1
            continue
        selected.add(group)
        key = request.fingerprint, page.fingerprint
        assert key not in seen
        seen.add(key)
        index = len(sources)
        sources.append(
            dict(
                index=index,
                ordinal=i,
                group=group,
                source=[d, u, v],
                q_pixels=key[0],
                p_pixels=key[1],
                question=book.add(request.cells),
                passage=book.add(page.cells),
            )
        )
        targets.append(dict(index=index, offsets=page.offsets, sites=labels, original=ok, missing=bad))
        counters["selected"] += 1
        if index % 250 == 249:
            print(index + 1, "passages", flush=True)
    assert sum(counters.values()) == len(series) and sources
    total_items = dict(
        documents=len(docs),
        components=len({row[0] for row in series}),
        questions=len(series),
        candidates=dict(counters),
        cells=sum(len(t["question"]) + len(t["passage"]) for t in sources),
        palette=len(book.cells),
        legal=sum(len(t["sites"]) for t in targets),
        bad_starts=sum(t["missing"] for t in targets),
        matched_starts=sum(t["original"] for t in targets),
    )
    return sources, targets, book, total_items


def release(pin):
    if not __debug__ or not pin or sha(ENROLL) != pin:
        raise ValueError("Incorrect source release")
    info = read(ENROLL)
    assert info["bindings"] == bind()
    assert set(info["files"]) == set(FILES)
    assert all(sha(BASE / k) == v for k, v in info["files"].items())
    return info


def inputs(pin):
    info = release(pin)
    yield from reopen(info)


def reopen(info):
    with ZipFile(BASE / "images.zip") as z:
        palette = paper.restore(z)
    i = -1
    for i, x in enumerate(load_rows(BASE / "questions.gz", info["files"]["questions.gz"])):
        assert i == x["index"]
        cells = []
        for label, name in (("question", "q_pixels"), ("passage", "p_pixels")):
            assert x[label] and all(
                isinstance(t, int) and not isinstance(t, bool) and 0 <= t < len(palette)
                for t in x[label]
            )
            field = Folio(tuple(palette[k] for k in x[label]))
            assert field.fingerprint == x[name] and field == field.strip_labels()
            cells.append(field)
        assert sum(map(len, cells)) <= 960
        yield x, *cells
    assert i + 1 == info["scope"]["candidates"]["selected"]


def main(source):
    cg = cpu()
    start = perf_counter()
    if source != SOURCE or ENROLL.exists() or BASE.exists():
        raise ValueError("Check source plan and output path")
    pins = bind()
    inputs, targets, palette, total = prepare(raw())
    BASE.mkdir(parents=True)
    palette.export(BASE / "images.zip")
    save_rows(BASE / "questions.gz", inputs)
    save_rows(BASE / "targets.gz", targets)
    info = dict(bindings=pins, files={k: sha(BASE / k) for k in FILES}, scope=total)
    for (item, q, p), r, ref in zip(reopen(info), inputs, targets, strict=True):
        assert item == r and r["index"] == ref["index"]
        assert all(p.take(range(a, b)).fingerprint == k for a, b, k in ref["sites"])
    write(ENROLL, info | dict(cost=receipt(cg, start)))
    print(total, sha(ENROLL), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
