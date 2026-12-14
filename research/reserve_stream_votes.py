"""Source-only diagnostics after the original single-container admission failed."""

from __future__ import annotations
from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile

from radial.stream_folio import Folio
from research import enroll_stream_votes as src
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

PLAN = "51a5869982432d6a40b636ccfeb53f92564e1d7e08b85424c070800f4c3adbbf"
DOCS = "f88d997a94a469c69dc14560c404abd3b44014700175bfffd9dc7abf69e679b0"
XQUAD = {
    "zh": "691d0b3359bc6b8faa8de931dfdfe21d50a65861ae348e32a0d1a0190b0c8835",
    "en": "e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29",
}
PUBLIC = src.PUBLIC
HERE = src.HERE
ENROLL = PUBLIC / "additional.json"
LOCAL = HERE / "additional"
PARTS = ("baidu", "en", "zh")


def path(lang):
    return src.twin.held.RAW / f"xquad.{lang}.json"


def bind():
    src.release(DOCS)
    if sha(PUBLIC / "additional.md") != PLAN or {k: sha(path(k)) for k in XQUAD} != XQUAD:
        raise ValueError("Unexpected source or rules")
    return dict(source=DOCS, plan=PLAN, xquad=XQUAD, code=sha("research/reserve_stream_votes.py"))


def flatten(docs):
    if len(docs) != 1 or docs[0]["title"] or any(len(p["qas"]) != 1 for p in docs[0]["paragraphs"]):
        raise ValueError("Unlike the publisher's empty container")
    return [dict(paragraphs=[p]) for p in docs[0]["paragraphs"]]


def coordinates(docs):
    for d, article in enumerate(docs):
        for p, paragraph in enumerate(article["paragraphs"]):
            for j, qa in enumerate(paragraph["qas"]):
                yield d, p, j, paragraph, qa


def raw(side):
    return src.raw() if side == "baidu" else read(path(side))["data"]


def address(docs, coords):
    d, p, j = coords
    row = docs[d]["paragraphs"][p]
    return row["qas"][j]["question"], row["context"]


def paragraphs():
    docs = src.raw()
    units = flatten(docs)
    assert len(units) == 1417
    rows, targets, book, stats = src.prepare(units)
    for row in rows:
        i, j, k = row["source"]
        assert j == k == 0 and row["ordinal"] == i
        row["source"] = [0, i, k]
        assert address(docs, row["source"]) == address(units, [i, j, k])
    [(original, q, p)] = list(src.inputs(DOCS))
    assert original == rows[0] and original["group"] == 0
    assert q.fingerprint == rows[0]["q_pixels"] and p.fingerprint == rows[0]["p_pixels"]
    stats["original_index"] = 0
    stats["paragraph_units"] = stats.pop("documents")
    return rows, targets, book, stats


def collection(docs):
    guard, _ = src.twin.protected()
    painter = src.Shaper()
    book = src.paper.Palette()
    count = Counter()
    rows, targets, ledger = [], [], []
    last = None
    for ordinal, (d, i, j, para, qa) in enumerate(coordinates(docs)):
        ledger.append((d, i, qa["id"]))
        q, p = qa["question"], para["context"]
        if not src.norm(q) or not src.norm(p):
            count["empty"] += 1
            continue
        if guard.overlaps(p) or guard.overlaps(q):
            count["protected"] += 1
            continue
        try:
            if last != (d, i):
                passage = painter(p)
                last = (d, i)
            question = painter(q)
        except src.UnavailableOutline:
            count["outline"] += 1
            continue
        except ValueError:
            count["rendering"] += 1
            continue
        if (
            not len(question.cells)
            or not len(passage.cells)
            or len(question.cells) + len(passage.cells) > 960
        ):
            count["length"] += 1
            continue
        labels, ok, bad = src.sites(passage, qa["answers"])
        if not labels:
            count["no_location"] += 1
            continue
        k = len(rows)
        rows.append(
            dict(
                index=k,
                ordinal=ordinal,
                group=d,
                source=[d, i, j],
                q_pixels=question.fingerprint,
                p_pixels=passage.fingerprint,
                question=book.add(question.cells),
                passage=book.add(passage.cells),
            )
        )
        targets.append(dict(index=k, offsets=passage.offsets, sites=labels, original=ok, missing=bad))
        count["selected"] += 1
    assert len(docs) == len({a["title"] for a in docs}) == 48
    assert len({(d, p) for d, p, _ in ledger}) == 240
    assert len(ledger) == len({k for _, _, k in ledger}) == sum(count.values()) == 1190
    total = dict(
        articles=48,
        paragraphs=240,
        questions=1190,
        candidates=dict(count),
        kept_articles=len({r["group"] for r in rows}),
        kept_paragraphs=len({tuple(r["source"][:2]) for r in rows}),
        cells=sum(len(r["question"]) + len(r["passage"]) for r in rows),
        palette=len(book.cells),
        legal=sum(len(r["sites"]) for r in targets),
        matched_starts=sum(r["original"] for r in targets),
        bad_starts=sum(r["missing"] for r in targets),
    )
    return rows, targets, book, total, ledger


def reopen(part, info):
    base = LOCAL / part
    with ZipFile(base / "images.zip") as z:
        bank = src.paper.restore(z)
    n = 0
    for item in load_rows(base / "questions.gz", info["files"]["questions.gz"]):
        assert n == item["index"]
        cells = []
        for name, key in [("question", "q_pixels"), ("passage", "p_pixels")]:
            ids = item[name]
            assert ids and all(
                isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(bank) for i in ids
            )
            visual = Folio(tuple(bank[i] for i in ids))
            assert visual == visual.strip_labels() and visual.fingerprint == item[key]
            cells.append(visual)
        assert sum(map(len, cells)) <= 960
        yield item, *cells
        n += 1
    assert n == info["scope"]["candidates"]["selected"]


def freeze(name, rows, targets, book, scope):
    base = LOCAL / name
    base.mkdir(parents=True)
    book.export(base / "images.zip")
    save_rows(base / "questions.gz", rows)
    save_rows(base / "targets.gz", targets)
    info = dict(scope=scope, files={k: sha(base / k) for k in src.FILES})
    for (item, q, p), original, label in zip(reopen(name, info), rows, targets, strict=True):
        assert item == original and label["index"] == item["index"]
        assert all(p.take(range(a, b)).fingerprint == f for a, b, f in label["sites"])
    print(name, scope, flush=True)
    return info


def signed(pin):
    if not __debug__ or not pin or sha(ENROLL) != pin:
        raise ValueError("Unknown diagnostic sets")
    info = read(ENROLL)
    assert info["bindings"] == bind() and tuple(info["parts"]) == PARTS
    for name, k in info["parts"].items():
        assert k["files"] == {f: sha(LOCAL / name / f) for f in src.FILES}
    return info


def main(pin):
    cg = cpu()
    start = perf_counter()
    if ENROLL.exists() or LOCAL.exists() or pin != PLAN:
        raise ValueError("Require unused diagnostic plan")
    binding = bind()
    parts = {"baidu": freeze("baidu", *paragraphs())}
    ids = {}
    ledgers = {}
    for name in PARTS[1:]:
        rows, labels, book, stats, ledger = collection(raw(name))
        parts[name] = freeze(name, rows, labels, book, stats)
        ids[name] = {ledger[t["ordinal"]] for t in rows}
        ledgers[name] = ledger
    # Use the article and paragraph attached to each shared ID. Question
    # order may differ between translations.
    assert set(ledgers["en"]) == set(ledgers["zh"])
    shared = ids["en"] & ids["zh"]
    paired = dict(
        articles=len({d for d, p, j in shared}),
        paragraphs=len({(d, p) for d, p, j in shared}),
        questions=len(shared),
    )
    write(ENROLL, dict(bindings=binding, parts=parts, paired=paired, cost=receipt(cg, start)))
    print(paired, sha(ENROLL), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
