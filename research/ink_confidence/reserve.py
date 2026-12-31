"""Select only training documents outside the existing visual fits and validation."""

from __future__ import annotations

from collections import defaultdict, Counter
import sys
from research.document_reading import enroll, geometry, projection as p, align
from research.visual_dialogue import common as c
from . import study as s

DATA = s.LOCAL / "course.gz"
MATCH = ("document", "page", "encoded", "pixels")


def exclude(pages, questions, validation):
    seen = {k: {r[k] for r in validation} for k in (*MATCH, "id")}
    reasons = defaultdict(set)
    overlap = Counter()
    for r in pages:
        for k in MATCH:
            if r[k] in seen[k]:
                reasons[r["document"]].add(k)
        for q in questions[r["page"]]:
            if q["id"] in seen["id"]:
                reasons[r["document"]].add("id")
    for v in reasons.values():
        overlap.update(v)
    return set(reasons), dict(sorted(overlap.items()))


def cohort():
    manifest = p.check(s.TRAIN, ("order.jsonl.gz",))
    v = enroll.verify(s.VAL)
    o = align.verify(s.OPTICAL)
    assert o["binding"]["projection"] == s.TRAIN
    src = list(p.order())
    z = [r for r in src if r["fold"] == "diagnostic"]
    docs = {r["document"] for r in z}
    assert docs == p.held(r["document"] for r in src)
    assert len(z) == 519 and len(docs) == 256
    assert manifest["cohort"]["diagnostic"]["pages"] == len(z)
    fitting = [r for r in src if r["fold"] == "training"]
    for k in MATCH:
        assert not {x[k] for x in fitting} & {x[k] for x in z}, k
    _, info = geometry.training_indices()
    questions = defaultdict(list)
    for q in info.values():
        assert q["data_split"] == "train"
        fields = dict(
            id=int(q["questionId"]),
            page=int(q["docId"]),
            document=q["ucsf_document_id"],
            number=int(q["ucsf_document_page_no"]),
            question=q["question"],
        )
        if fields["document"] in docs:
            questions[fields["page"]].append(fields)
    assert sum(map(len, questions.values())) == 2097
    assert set(questions) == {r["page"] for r in z}
    assert all(x["document"] == r["document"] for r in z for x in questions[r["page"]])
    overlap, counts = exclude(z, questions, v)
    use = {r["page"] for r in z if r["document"] not in overlap}
    valid_questions = {c.normalize(r["question"]) for r in v}
    result = []
    for r in z:
        if r["page"] in use:
            for request in questions[r["page"]]:
                result.append(
                    dict(
                        **request,
                        order=r["index"],
                        encoded=r["encoded"],
                        pixels=r["pixels"],
                        query=c.digest(request["question"]),
                    )
                )
    assert not set(r["id"] for r in result) & {x["id"] for x in v}
    return result, dict(
        original=dict(pages=len(z), documents=len(docs), questions=2097),
        excluded_documents=len(overlap),
        exclusions=counts,
        documents=len(docs) - len(overlap),
        pages=len(use),
        questions=len(result),
        wording_overlap=sum(
            c.normalize(r["question"]) in valid_questions for r in result
        ),
        ids=c.digest("".join(str(r["id"]) + "\n" for r in result)),
    )


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "reserve",
        p.OUT,
        enroll.PUBLIC,
        align.OUT,
        *[
            "research/document_reading/" + k + ".py"
            for k in (
                "archives",
                "enroll",
                "projection",
                "geometry",
                "training_words",
                "align",
            )
        ],
    )
    result, info = cohort()
    c.rows(DATA, result)
    print(info, flush=True)
    s.end(
        "reserve",
        t,
        b,
        [DATA],
        population=info,
        qualified=info["documents"] >= 32 and info["questions"] >= 256,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
