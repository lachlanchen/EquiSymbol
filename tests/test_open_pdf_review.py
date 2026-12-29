"""Reject apparent wins on a switched page, repeated request or order."""

import numpy as np

from equisymbol.document_eye import open_pdf, routes, embedding
from research.open_pdf import trial, check, study


def test_scores_and_every_rank():
    v = np.eye(4, embedding.WIDTH, dtype=np.float32)
    vs = v[:3].copy()
    ids = ["a" * 64, "b" * 64, "c" * 64]
    book = routes.Frames(tuple(ids), vs)
    q = v[[2]]
    scores = book.scores(q[0])
    perm, ties, _ = routes.ranking(scores)
    evidence = dict(calls=4, **open_pdf.receipt(book, q[0], scores, perm))
    entry = dict(count=3, sha="paper", questions=[dict(ink="ink", row=5)])
    address = dict(
        number=3,
        rgb=ids[-1],
        pdf="paper",
        count=3,
        book=None,
        rank=dict(
            method="picture",
            reused=False,
            question="ink",
            ties=ties,
            results=[dict(page=j + 1, score=float(scores[j])) for j in perm.tolist()],
        ),
    )
    row = dict(row=5, second=False, address=address, audit=evidence)
    rank = dict(
        row=5,
        query="ink",
        results=dict(picture=dict(order=[3, 1, 2], found=True, ties=1)),
    )
    target = dict(row=5, ink="ink", arms=dict(picture=dict(page=3, rgb=ids[-1])))

    def cells():
        return check.vector_check(row, 0, entry, book, q, rank, target)

    assert all(cells().values())
    evidence["order"] = [3, 2, 1]
    assert not cells()["order"] and cells()["chosen"]
    row["second"] = True
    assert not cells()["cache"]
    evidence["calls"] = 1
    address["rank"]["reused"] = True
    assert cells()["cache"]
    evidence["page_vectors"] = "damaged"
    assert not cells()["page_vectors"]


def test_faster_requires_three_and_same_features():
    assert trial.STAGE == "trial"
    report = []
    for i in range(3):
        for a in study.ARMS if not i % 2 else study.ARMS[::-1]:
            report.append(
                dict(
                    arm=a,
                    seconds=2 if a == "serial" else 1,
                    peak=dict(allocated=2048),
                    address=dict(
                        number=3,
                        count=16,
                        pdf=study.ARTICLE,
                        rgb="page",
                        rank=dict(reused=False),
                    ),
                    round=i,
                    audit=dict(
                        calls=17,
                        bytes=512,
                        scores="score",
                        order=[3],
                        identities=["one"],
                        question_vector="question",
                        page_vectors="pages",
                    ),
                )
            )
    assert check.measure(report)["passed"]
    report[2]["seconds"] = 2
    assert not check.measure(report)["passed"]
    report[2]["seconds"] = 1
    report[-1]["audit"]["question_vector"] = "other"
    assert not check.measure(report)["passed"]
