"""Locate visual supervision in separated training pages. Never sample on test geometry."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import unicodedata

from research.document_reading import align, enroll, geometry, projection
from research.glyph_law.inputs import bounds, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

PUB = Path("evidence/stream-v1/visual-localization")
LOCAL = Path(".local/stream-v1/visual-localization")
CODE = Path("research/visual_localization")
DOC = PUB.parent / "document-reading"
PINS = {
    "appearance": "c0da0c1a9e8faf6ac7decab18356630c150d421fd364b2eee46e50fc25814627",
    "projection": "0f3ee211336b715172c28894caadda73aacacb0ea3e7b2b2f9f1524086788271",
    "validation": "2730d05fb3362aaf765c6f0a2dfdc7b7263df7b9a3536f867678ebb3c16c7b10",
    "questions": "a71d00583f32c2c5ba56b29127151b1efbc6d47dac69b7154aee390753c8b985",
    "read": "c10872ece80beab7f07bc7cb5791fb59d1d6d58e2402424988e033521e11a97b",
    "locate": "f83dd055f09c78e15fcf10719498a46701689f4175fc04b1b08354fa7beacd0b",
    "plan": "571465f0e1338512d36b11853f17efe2c177be526581fe5fca3fde27a450408b",
}
WIDTH = 16
OUT = PUB / "population.json"
TRAIN = LOCAL / "supervision.gz"
PANEL = LOCAL / "diagnostic.gz"


def digest(x):
    return sha256(
        json.dumps(
            x,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def bind():
    if not __debug__ or sha(PUB / "protocol.md") != PINS["plan"]:
        raise ValueError("Require original visual protocol")
    for k, v in {
        "questions": "requests",
        "locate": "locate",
        "read": "read",
        "validation": "reservation",
        "projection": "projection",
        "appearance": "alignment",
    }.items():
        if sha(DOC / (v + ".json")) != PINS[k]:
            raise ValueError("Unverified file " + k)
    return dict(
        pins=PINS,
        code={
            str(f): sha(f)
            for f in [
                Path(__file__).relative_to(Path.cwd())
                if Path(__file__).is_absolute()
                else Path(__file__),
                *[
                    Path(c.__file__).relative_to(Path.cwd())
                    for c in (align, projection, enroll, geometry)
                ],
            ]
        },
    )


def reduce_piece(s):
    return "".join(unicodedata.normalize("NFKC", s).casefold().split())


def trimmed(s):
    # Trim enclosing and sentence punctuation only. Preserve a leading decimal
    # point, minus signs, hash marks, slashes and percent signs.
    boundary = "()[{<>}]\"‘’“”',;:!?"
    return s.lstrip(boundary).rstrip(boundary + ".")


def targets(answers):
    z = (trimmed(reduce_piece(x)) for x in answers)
    return {s for s in z if any(c.isalnum() for c in s)}


def spans(words, requested):
    """All exact word spans, keeping punctuation inside the span significant."""
    out = defaultdict(list)
    if not requested:
        return out
    high = max(map(len, requested))
    pieces = [reduce_piece(w) for w in words]
    for a, s in enumerate(pieces):
        if not s:
            continue
        together = ""
        for end in range(a, min(a + WIDTH, len(pieces))):
            if not pieces[end]:
                break
            together += pieces[end]
            key = trimmed(together)
            if len(key) > high:
                break
            if key in requested:
                out[key].append((a, end + 1))
    return out


def candidates(lookup, keys):
    return sorted({v for k in keys for v in lookup.get(k, ())})


def project(ranges, from_ref):
    out = set()
    for a, b in ranges:
        i = from_ref.get(a)
        if i is not None and all(from_ref.get(k) == i + k - a for k in range(a + 1, b)):
            out.add((i, i + b - a))
    return sorted(out)


def projected(page, truth, queries):
    words = [targets(row["answers"]) for row in queries]
    wanted = set().union(*words)
    lookup = spans(truth["words"], wanted)
    weaker = spans(align.strings(page), wanted)
    back = {v: k for k, v in align.pairs(page, truth["rectangles"]).items()}
    for row, choices in zip(queries, words, strict=True):
        matched = candidates(lookup, choices)
        lifted = project(matched, back)
        via = "original" if lifted else "automatic"
        positives = lifted or candidates(weaker, choices)
        yield dict(
            id=row["questionId"],
            question=row["question"],
            original=len(matched),
            via=via if positives else "missing",
            targets=[list(span) for span in positives],
        )


def entry(meta, qs):
    return {
        k: meta[k] for k in ("index", "page", "document", "encoded", "pixels", "size")
    } | dict(queries=qs)


def make():
    rule = projection.check(PINS["projection"], ("order.jsonl.gz",))
    proof = align.verify(PINS["appearance"])
    assert proof["binding"] == align.binding(
        PINS["projection"], PINS["locate"], PINS["read"]
    )
    assert rule["n_pages"] == 10194
    docs = geometry.texts()
    public = enroll.selected(enroll.verify(PINS["validation"]))
    assert len(public) == 256
    meta = list(projection.order())
    assert projection.condition([r.copy() for r in meta]) == meta
    selected = {r["page"] for r in meta if r["fold"] == "training"}
    # No validation OCR, diagnostic annotation, or diagnostic answer is used as supervision.
    boxes = {
        k: projection.detect_only(geometry.page(v))
        for k, v in geometry.records()
        if k in selected and str(v["status"]).lower() == "succeeded"
    }
    assert boxes.keys() == selected
    training = []
    diagnostic = []
    for row, words, error in align.stored():
        queries = docs.pop(row["page"])
        assert all(q["ucsf_document_id"] == row["document"] for q in queries)
        if row["fold"] == "diagnostic":
            diagnostic.append(
                entry(
                    row,
                    [dict(id=q["questionId"], question=q["question"]) for q in queries],
                )
            )
        elif row["fold"] == "training":
            ref = boxes.pop(row["page"])
            assert list(ref["size"]) == row["size"]
            info = list(projected(words, ref, queries))
            # Only proposal coordinates, line indices and detector confidence survive.
            signals = {
                k: getattr(words, k).tolist() for k in ("boxes", "lines", "scores")
            }
            training.append(
                entry(row, info) | dict(failure=error is not None, **signals)
            )
        else:
            assert row["fold"] == "overlap"
        if row["index"] % 1000 == 999:
            print(
                "processed",
                row["index"] + 1,
                len(training),
                sum(bool(q["targets"]) for r in training for q in r["queries"]),
                flush=True,
            )
    assert not boxes and not docs
    return (
        training,
        diagnostic,
        digest([(r["index"], r["id"], r["encoded"]) for r in public]),
    )


def summary(train, test):
    for key in ("pixels", "page", "document", "encoded"):
        assert not {r[key] for r in train}.intersection(r[key] for r in test)
    a = [q for r in train for q in r["queries"]]
    b = [q for r in test for q in r["queries"]]
    assert (
        len(train) == 9675
        and len(a) == 37366
        and len(test) == 519
        and len({r["document"] for r in test}) == 256
    )
    assert all(set(q) == {"question", "id"} for q in b)
    assert len(set(q["id"] for q in a + b)) == len(a + b)
    assert all(len(r["scores"]) == len(r["lines"]) == len(r["boxes"]) for r in train)
    assert all(
        0 <= i < j <= len(r["boxes"]) and j - i <= WIDTH
        for r in train
        for q in r["queries"]
        for i, j in q["targets"]
    )
    kept = [r for r in train if any(q["targets"] for q in r["queries"])]
    eligible = [q for q in a if q["targets"]]
    groups = len({r["document"] for r in kept})
    return dict(
        questions=len(a),
        pages=len(train),
        documents=len({r["document"] for r in train}),
        original_hits=sum(q["original"] > 0 for q in a),
        methods=dict(Counter(q["via"] for q in a)),
        proposals=sum(len(r["boxes"]) for r in train),
        max_proposals=max(len(r["boxes"]) for r in train),
        max_queries=max(len(r["queries"]) for r in train),
        failures=sum(r["failure"] for r in train),
        eligible_pages=len(kept),
        eligible_documents=groups,
        eligible_questions=len(eligible),
        eligible_proposals=sum(
            len(r["boxes"]) * sum(bool(q["targets"]) for q in r["queries"])
            for r in kept
        ),
        multiple=sum(len(q["targets"]) > 1 for q in eligible),
        diagnostic_questions=len(b),
        diagnostic_pages=len(test),
        diagnostic_documents=256,
        validation=256,
        qualified=groups >= 2000 and len(eligible) >= 10000,
    )


def check(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Verify the visual training release")
    z = read(OUT)
    if z["binding"] != bind() or not z["counts"]["qualified"]:
        raise ValueError("Incomplete visual training release")
    if sha(TRAIN) != z["training"] or sha(PANEL) != z["panel"]:
        raise ValueError("Damaged records")
    return z


def enrolled(pin):
    meta = check(pin)
    a = list(load_rows(TRAIN, meta["training"]))
    b = list(load_rows(PANEL, meta["panel"]))
    assert summary(a, b) == meta["counts"]
    return a, b


def main(plan):
    started = perf_counter()
    os.umask(0o077)
    cg = bounds(6, False)
    if plan != PINS["plan"] or any(p.exists() for p in (OUT, TRAIN, PANEL)):
        raise ValueError("Preserve training evidence")
    binding = bind()
    train, diag, subset = make()
    stat = summary(train, diag)
    pa = save_rows(TRAIN, train)
    pb = save_rows(PANEL, diag)
    assert all(x == y for x, y in zip(train, load_rows(TRAIN, pa), strict=True))
    assert list(load_rows(PANEL, pb)) == diag
    cost = receipt(cg, started)
    assert cost["seconds"] < 1500 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            binding=binding,
            training=pa,
            panel=pb,
            subset=subset,
            counts=stat,
            cost=cost,
        ),
    )
    print("terminal", sha(OUT), stat, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
