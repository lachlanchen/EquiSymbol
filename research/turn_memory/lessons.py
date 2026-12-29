"""Supervise physical locations and whole replies on training stories.

A rationale is a training signal for attention. It is never consulted to
obtain the reader's recurrent state, at fit or deployment.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import string
import numpy as np

from .census import norm, ink, ASK, WIDTH, PIECES
from .study import key

MAX_TARGETS = 8
THRESHOLD = 128


def vocabulary(training):
    totals = Counter()
    seen = defaultdict(Counter)
    for x in training:
        for a in x["answers"]:
            word = ink(a["input_text"]).strip()
            k = norm(word)
            if k and len(word) <= WIDTH:
                totals[k] += 1
                seen[k][word] += 1
    order = sorted(
        (k for k in totals if totals[k] >= THRESHOLD),
        key=lambda k: (-totals[k], k.encode()),
    )
    preferred = [min(seen[k], key=lambda w: (-seen[k][w], w.encode())) for k in order]
    assert list(map(norm, preferred)) == order
    return preferred, [totals[k] for k in order]


@dataclass(frozen=True)
class Piece:
    key: str
    start: int
    end: int


def pieces(text):
    for m in PIECES.finditer(text):
        tok = m[0]
        body = norm(tok)
        if not body:
            continue
        left = m.start() + (len(tok) - len(tok.lstrip(string.punctuation)))
        right = m.start() + len(tok.rstrip(string.punctuation))
        assert left < right and norm(text[left:right]) == body and " " not in body
        yield Piece(body, left, right)


def alignment(p, words, at, answer, ra, bank):
    """Cover complete equivalence classes before considering weak spans."""
    q = norm(answer)
    if not q:
        return [], -1, 0.0
    symbol = bank.get(q, -1)
    ref = q.split()
    lo, hi = ra
    hits = []
    for i in at.get(ref[0], ()):
        j = i + len(ref) - 1
        if j >= len(words) or words[j].end - words[i].start > WIDTH:
            continue
        if all(w.key == v for w, v in zip(words[i : j + 1], ref, strict=True)):
            pair = (words[i].start, words[j].end)
            assert norm(p[pair[0] : pair[1]]) == q
            hits.append(pair)
    if hits or symbol >= 0:
        near = [(a, b) for a, b in hits if lo <= a and b <= hi]
        return (near or hits)[:MAX_TARGETS], symbol, 1.0
    if lo < 0:
        return [], -1, 0.0
    # Token F1 on complete word units. The optimum can always be shortened
    # until it starts and ends on a token from the response.
    pool = [w for w in words if w.start >= lo and w.end <= hi]
    aim = Counter(ref)
    best = None
    for j, w in enumerate(pool):
        if w.key not in aim:
            continue
        seen = Counter()
        credit = 0
        for k in range(j, len(pool)):
            end = pool[k]
            if end.end - w.start > WIDTH:
                break
            label = end.key
            seen[label] += 1
            if seen[label] <= aim[label]:
                credit += 1
                denom = len(ref) + k - j + 1
                if 4 * credit >= denom:
                    item = (2 * credit / denom, -(end.end - w.start), -w.start)
                    if best is None or item > best:
                        best = item
    if best is None:
        return [], -1, 0.0
    score, m, a = best
    assert 0.5 <= score <= 1
    return [(-a, -a - m)], -1, 0.5


def labels(stories, bank):
    lookup = {norm(k): i for i, k in enumerate(bank)}
    records = []
    extra = []
    tally = Counter()
    repeated = []
    classes = Counter()
    for story in stories:
        p = ink(story["story"])
        words = list(pieces(p))
        assert " ".join(w.key for w in words) == norm(p)
        at = defaultdict(list)
        for j, token in enumerate(words):
            at[token.key].append(j)
        prev = ""
        for i, (question, answer) in enumerate(
            zip(story["questions"], story["answers"], strict=True)
        ):
            q = ink(question["input_text"])
            combined = prev + " " + q if prev and len(prev) + len(q) < ASK else q
            prev = q
            start, end = answer["span_start"], answer["span_end"]
            rationale = (
                (start, end)
                if (
                    0 <= start < end <= len(p)
                    and p[start:end] == ink(answer["span_text"])
                )
                else (-1, -1)
            )
            hits, category, scale = alignment(
                p, words, at, answer["input_text"], rationale, lookup
            )
            if scale == 1.0:
                name = (
                    "both"
                    if hits and category >= 0
                    else ("exact_span" if hits else "exact_bank")
                )
            else:
                name = "weak" if hits else "none"
            tally[name] += 1
            if category >= 0:
                classes[category] += 1
            if i == 0:
                tally["first"] += 1
            if len(hits) > 1:
                tally["ambiguous"] += 1
            if rationale[0] >= 0:
                tally["rationale"] += 1
            if rationale[0] < 0 and not scale:
                tally["neither"] += 1
            records.append(
                dict(
                    id=key(story["id"], i),
                    passage=p,
                    question=q,
                    language="en",
                    collection="CoQA",
                    sites=hits,
                    absent=not hits,
                )
            )
            extra.append([i, *rationale, category, int(2 * scale)])
            repeated.append(combined)
    assert len({v["id"] for v in records}) == len(records)
    return (
        records,
        repeated,
        np.asarray(extra, "<i4"),
        dict(counts=tally, classes=[classes[i] for i in range(len(bank))]),
    )
