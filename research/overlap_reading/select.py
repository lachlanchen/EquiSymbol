"""Intact long questions. Only public position ledgers and aggregate counts leave the machine."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter
import sys

from research.evidence_geometry import reserve as last
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/overlap-reading/")
PRIVATE = Path(".local/stream-v1/overlap-reading/")
OUT = PUBLIC / "sources.json"
X, Y = PRIVATE / "inputs.json", PRIVATE / "targets.json"
NAMES = ("en-reddit", "en-news", "en-reviews")
MIN = dict(zip(NAMES, (48, 24, 24)))
KEEP = 64
PRE = 96
POLICY = "63b5152afcfe44b0260cb74c53dba01af76f456075ede6aff138014501d2d8ab"
EARLIER = "275cbdc204a8d3781330abffe454c7e1c8ec3c052e554a798a80abb58b350bcd"
basis, norm, first = last.basis, last.norm, last.first


def uid(key, p):
    return sha256("\0".join(("overlap-reading-v1", key, p)).encode()).hexdigest()


def pair(page, questions, printable, blocked, c):
    options = []
    for q in questions:
        query = last.horizontal(q["question"])
        sites = first.sites(
            page,
            [
                dict(text=last.horizontal(a["text"]), answer_start=a["answer_start"])
                for a in q["answers"]
            ],
        )
        if not sites:
            c["nonextractive"] += 1
        elif not 1 <= len(query) <= 256 or not norm(query):
            c["query_width"] += 1
        elif norm(query) in blocked:
            c["repeated_query"] += 1
        elif not printable.supports(query):
            c["unprintable_query"] += 1
        else:
            options.append((query, q["id"], sites))
    for a, b in combinations(options, 2):
        if norm(a[0]) == norm(b[0]):
            continue
        if {page[i:j] for i, j in a[2]} & {page[i:j] for i, j in b[2]}:
            continue
        if any(i < y and x < j for i, j in a[2] for x, y in b[2]):
            continue
        return a, b
    return None


def bind():
    if not __debug__ or sha(PUBLIC / "protocol.md") != POLICY or sha(last.OUT) != EARLIER:
        raise ValueError("Require the original study and previous roster")
    v = read(last.OUT)
    assert v["bindings"] == last.binding()
    return dict(
        previous=EARLIER,
        policy=POLICY,
        code=sha(__file__),
        sources=v["bindings"],
        maxima=[PRE, KEEP],
        minimum=MIN,
    )


def choose():
    first.originals()
    original = [(k, d, p, qs) for k in last.prior.NAMES for d, p, qs in first.records(k)]
    editions = last.editions()
    more = [z for k, v in editions.items() for z in last.records(k, v)]
    prior = last.prior
    old = last.old
    cohorts = [
        (original, first.inputs(old.PREVIOUS), first.uid),
        (original, old.inputs(basis.PREVIOUS), old.uid),
        (original, basis.inputs(prior.PREVIOUS), basis.uid),
        (original, prior.inputs(last.PREVIOUS), prior.uid),
        (more, last.inputs(EARLIER), last.uid),
    ]
    raw = [
        (k, d, last.horizontal(p), qs)
        for k, d, p, qs in more + original
        if k in NAMES and 960 < len(p) <= 4096
    ]
    assert [sum(1 for key, *_ in raw if key == k) for k in NAMES] == [411, 410, 422]
    previous, blocked, census = first.overlap(raw)
    history = old.History(blocked)
    for archive, selected, identify in cohorts:
        basis.remember(history, archive, selected, identify)
    meta = last.corpus.verified(prior.POPULATION)
    oldq, hits = basis.course(
        [p for k, d, p, qs in raw],
        prior.earlier_requests(meta, read(last.supplementary.PUBLIC / "population.json")),
    )
    history.questions.update(oldq)
    print("screens", len(raw), len(previous), len(hits), flush=True)
    fonts = basis.Both("en")
    counts = {k: Counter() for k in NAMES}
    candidates = {k: [] for k in NAMES}
    for i, (k, d, p, qs) in enumerate(raw):
        c = counts[k]
        c["long"] += 1
        if not norm(d):
            c["empty"] += 1
        elif i in previous:
            c["earlier"] += 1
        elif norm(d) in history.documents:
            c["old_title"] += 1
        elif history.overlaps(p):
            c["prior_run"] += 1
        elif i in hits:
            c["training_run"] += 1
        elif not fonts.supports(p):
            c["unsupported"] += 1
        else:
            candidates[k].append((uid(k, p), d, p, qs))
    x, y = [], []
    for k in NAMES:
        c = counts[k]
        c["eligible"] = len(candidates[k])
        for sig, d, p, qs in sorted(candidates[k], key=lambda row: row[0]):
            c["visited"] += 1
            if norm(d) in history.documents or history.overlaps(p):
                c["repeat"] += 1
                continue
            found = pair(p, qs, fonts, history.questions, c)
            if not found:
                c["no_pair"] += 1
                continue
            text = [item[0] for item in found]
            x.append(dict(key=k, id=sig, passage=p, questions=text))
            y.append(
                dict(key=k, id=sig, ids=[item[1] for item in found], targets=[item[2] for item in found])
            )
            history.remember(d, p, text)
            c["enrolled"] += 1
            if c["enrolled"] == PRE:
                break
    assert first.inputs_are_closed(x, y)
    return (
        x,
        y,
        counts,
        dict(
            census=census,
            earlier=[len(q) for _, q, _ in cohorts],
            course_questions=len(oldq),
            matching=len(hits),
        ),
    )


def inputs(pin):
    if not pin or not __debug__ or sha(OUT) != pin:
        raise ValueError("Use the original long inputs")
    data = read(OUT)
    assert bind() == data["bindings"] and data["inputs"] == sha(X)
    x = read(X)
    assert all(
        set(z) == {"id", "key", "passage", "questions"}
        and z["id"] == uid(z["key"], z["passage"])
        and 961 <= len(z["passage"]) <= 4096
        and len(z["questions"]) == 2
        and all(1 <= len(q) <= 256 for q in z["questions"])
        for z in x
    )
    assert len({norm(q) for z in x for q in z["questions"]}) == 2 * len(x)
    assert (
        data["addresses"]
        == [z["id"] for z in x]
        == [u for k in NAMES for u in sorted(z["id"] for z in x if z["key"] == k)[:PRE]]
    )
    return x


def main(policy):
    base = cpu()
    t = perf_counter()
    if policy != POLICY or any(p.exists() for p in (OUT, X, Y)):
        raise ValueError("Preserve the enrolled long paragraphs")
    fixed = bind()
    x, y, count, past = choose()
    write(X, x)
    write(Y, y)
    write(
        OUT,
        dict(
            bindings=fixed,
            counts=count,
            history=past,
            inputs=sha(X),
            targets=sha(Y),
            addresses=[z["id"] for z in x],
            cost=receipt(base, t),
        ),
    )
    assert inputs(sha(OUT)) == x
    print("terminal", {k: c["enrolled"] for k, c in count.items()}, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
