"""Pre-fit census of the second question panel. No prediction access."""

import json
from collections import Counter
from research.stream_whole_sources import (
    P,
    D,
    RAW,
    SOURCE,
    sha,
    hashed,
    read,
    write,
    acquire,
    selected,
    earlier,
)
from research.stream_pointer_questions import questions
from research.stream_whole_questions import requests, targets
from research.train_stream_drawing import PLAN, SCHEDULE

STUDY = P / "roster.json"
CHECK = D / "reviewed.json"
NEW = "d0832bf2728e03d468c6595e07b901a0985bf43d346883c196ec854e05386600"
OLD = "67614fff1726035363e8aad490c6ed160effe66983d37fa751ed5c5d20b6d7d0"
DRAFT = "409d53aeb15214d7ed8880683d64815675d30ae6fff413743de5c619e7c8ee2f"
REVIEW = "ce4379d126b5ce5370d2ce39267ca190c635268a238dbc15215213d23cfc6bd3"
PRIOR = "deb1707068d1380c3109e035b6267994a7508977524578db19d55bce96e2d7cc"
PANELS = ("fresh", "same_phrases")


def bind():
    if (
        sha(P / "enrollment.json") != OLD
        or sha(SOURCE) != NEW
        or sha(CHECK) != REVIEW
        or sha(RAW) != DRAFT
        or sha(P.parent / "pointer" / "result.json") != PRIOR
        or sha(SCHEDULE) != "99ecc41321b11e8a355118f5b10ef6e908f6c4e207cd671c57b40ae698c4a9df"
    ):
        raise ValueError("Different material")
    return {
        str(j): sha(j)
        for j in (
            SOURCE,
            P / "enrollment.json",
            P / "plan.md",
            P.parent / "pointer" / "result.json",
            SCHEDULE,
            "research/seal_stream_whole.py",
            "research/stream_pointer_questions.py",
            "research/stream_whole_questions.py",
        )
    }


def checked(pin):
    if not pin or sha(STUDY) != pin or bind() != read(STUDY)["bindings"]:
        raise ValueError("Unverified follow-up")
    return read(STUDY)


def queries(i, part):
    if part not in PANELS:
        raise ValueError(part)
    return requests(i) if part == "fresh" else questions(i)


def refs():
    if sha(CHECK) != REVIEW or sha(RAW) != DRAFT:
        raise ValueError("Altered marks")
    for i, (row, guess, ref) in enumerate(zip(selected(NEW), read(RAW), read(CHECK), strict=True)):
        assert row["id"] == ref["id"] == guess["page"] and row["png"] == ref["png"] == guess["png"]
        boxes = [b["box"] for b in guess["hits"]]
        if i == 49:
            assert boxes.pop() == [707, 1161, 848, 1220]
        assert boxes == [b for b, k in ref["marks"]]
        yield row, ref["marks"]


def distribution(bank, cases):
    labels = Counter()
    metrics = Counter()
    tags = Counter()
    all_q = set()
    ids = []
    for i, (row, hits) in enumerate(cases):
        t = [s for _, s in hits]
        labels.update(t)
        for q in queries(i, bank):
            keys = targets(q, t)
            ids.append([row["id"], q["prompt"], keys])
            all_q.add(q["question"])
            tags[q["kind"]] += 1
            metrics["present" if keys else "missing"] += 1
            metrics["repeat"] += int(len(set(keys)) != len(keys))
            metrics["answers"] += len(keys)
    return all_q, dict(
        requests=len(ids),
        measurements=metrics,
        queries=tags,
        marks=labels,
        distinct=len(all_q),
        roster=hashed(json.dumps(ids, separators=(",", ":")).encode()),
    )


def enroll():
    if STUDY.exists():
        raise FileExistsError(STUDY)
    bindings = bind()
    roster = read(SOURCE)
    assert roster["roster"] == read(P / "enrollment.json")["roster"]
    cases = list(refs())
    assert len(cases) == 64
    ids = {r["id"] for r, m in cases}
    assert not ids & {r["id"] for r in earlier()}
    for row, marks in cases:
        w, h = acquire(row).size
        assert all(0 <= x < u <= w and 0 <= y < v <= h for (x, y, u, v), s in marks)
        assert all(a[1] < b[1] for (a, _), (b, _) in zip(marks, marks[1:]))
    qs = {}
    reports = {}
    for part in PANELS:
        qs[part], reports[part] = distribution(part, cases)
    assert not qs["fresh"] & qs["same_phrases"]
    assert sha(PLAN) == read(SCHEDULE)["plan"]

    def folded(a):
        return " ".join(a.casefold().split())

    exposed = {}
    for part in ("fit", "dev"):
        f = PLAN.parent / (part + "-requests.jsonl")
        assert sha(f) == read(PLAN)["records"][part]["sha256"]
        with f.open(encoding="utf8") as h:
            words = set(folded(json.loads(a)[0]) for a in h)
        exposed[part] = {k: sum(folded(q) in words for q in s) for k, s in qs.items()}
    write(
        STUDY,
        dict(
            bindings=bindings,
            review=REVIEW,
            proposed=DRAFT,
            n_images=len(cases),
            overlap=exposed,
            panels=reports,
            notes=[
                "An overlay origin correction preceded the first review. The two reservations have identical input rows.",
                "All columns visually checked by a model. One proposed box was a parenthetical instruction, removed before fitting.",
                "Only hashes and aggregates are public. Older text training includes lines from some pages.",
            ],
        ),
    )
    print(sha(STUDY), exposed, reports)


if __name__ == "__main__":
    enroll()
