"""Recompute every comparison from the original visual vectors and reply images."""

from collections import Counter
from zipfile import ZipFile
import sys
import numpy as np
from equisymbol.document_eye import library, pages
from research.reading_glance import seal as visible
from research.long_documents import encode, write
from research.reading_library.write import CORE
from research.reading_shelf.study import timing
from . import study as u
from .study import c, d

STAGE = "check"


def vector_check(row, idx, entry, frames, queries, ranking, reply):
    q = entry["questions"][idx]
    data = row["address"]
    a = row["audit"]
    n = entry["count"]
    feature = queries[idx]
    score = np.asarray(frames.vectors, dtype="<f8") @ feature.astype("<f8")
    result = ranking["results"]["picture"]
    order = sorted(range(1, n + 1), key=lambda i: -score[i - 1])
    assert ranking["row"] == reply["row"] == q["row"] == row["row"]
    assert result["order"] == order and result["found"]
    target = reply["arms"]["picture"]
    assert (
        target["page"] == order[0] and target["rgb"] == frames.identities[order[0] - 1]
    )
    rank = data["rank"]
    return dict(
        source=data["pdf"] == entry["sha"]
        and data["count"] == n
        and data["book"] is None,
        image_ids=a["identities"] == list(frames.identities),
        page_vectors=a["page_vectors"] == c.digest(frames.vectors.tobytes()),
        question_vectors=a["question_vector"] == c.digest(feature.tobytes()),
        question_ink=rank["question"] == q["ink"] == ranking["query"] == reply["ink"],
        scores=a["scores"] == c.digest(score.tobytes()),
        order=order == a["order"]
        and rank["ties"] == result["ties"]
        and rank["results"]
        == [dict(page=i, score=float(score[i - 1])) for i in order[:12]],
        chosen=data["number"] == target["page"] and data["rgb"] == target["rgb"],
        cache=rank["method"] == "picture"
        and rank["reused"] == bool(idx or row["second"])
        and a["calls"] == (1 if row["second"] else n + 1),
    )


def message_check(bank, record, release, q, g, reply):
    actual = record["record"]
    ids = {k: bank.read(f'{q["row"]}/{k}') for k in CORE}
    visible.replay(actual, ids)
    with ZipFile(d.file(release, write.name(g))) as earlier:
        first = write.read(earlier, release["bindings"], release["rank"], g)["cards"][0]
        assert first["row"] == q["row"]
        item = first["pixels"][reply["rgb"]]
        expected = item["record"]
        answers = {k: earlier.read(f'{q["row"]}/{item["page"]}/{k}') for k in CORE}
        visible.replay(expected, answers)
    assert reply["reply"] == expected["answer"]
    return (
        actual["answer"] == reply["reply"]
        and ids == answers
        and all(
            expected[k] == actual[k]
            for k in ("writer", "budget", "question", "view", "limit", "rectangles")
        )
    )


def measure(data):
    assert len(data) == 6
    groups = []
    for i in range(3):
        x, y = data[2 * i : 2 * i + 2]
        assert (x["arm"], y["arm"]) == (u.ARMS if i % 2 == 0 else u.ARMS[::-1])
        assert x["round"] == y["round"] == i
        a, b = (x, y) if i % 2 == 0 else (y, x)
        assert b["audit"]["calls"] == 17 and b["audit"]["bytes"] > 0
        same = all(
            a["audit"][k] == b["audit"][k]
            for k in (
                "identities",
                "page_vectors",
                "question_vector",
                "scores",
                "order",
            )
        )
        same &= all(
            a["address"][k] == b["address"][k]
            for k in ("number", "count", "pdf", "rgb")
        )
        for r in (a, b):
            assert r["address"]["pdf"] == u.ARTICLE and r["address"]["count"] == 16
            assert not r["address"]["rank"]["reused"] and r["seconds"] > 0
        groups.append(
            dict(
                same=same,
                serial=a["seconds"],
                staged=b["seconds"],
                ratio=a["seconds"] / b["seconds"],
            )
        )
    medians = {k: timing(groups, k) for k in u.ARMS}
    return dict(
        pairs=groups,
        timing=medians,
        peak_bytes={
            arm: max(r["peak"]["allocated"] for r in data if r["arm"] == arm)
            for arm in u.ARMS
        },
        passed=all(r["same"] and r["ratio"] > 1 for r in groups),
    )


def main(pin):
    tic, b = u.begin(
        STAGE,
        u.path("trial"),
        u.R / "trial.py",
        d.R / "write.py",
        "research/reading_glance/seal.py",
    )
    own = c.read(u.path("trial"), pin)
    assert own["bindings"][str(u.A / "protocol.md")] == u.PLAN
    c.verify(own["bindings"])
    roster, books, ranking, replies, release, vectors = u.upstream(own["check"])
    rows = list(c.consume(u.W / u.RECORDS, own["files"][u.RECORDS]))
    direct = answers = repeat = compared = 0
    new = Counter()
    every = Counter()
    with ZipFile(c.check(u.W / u.DECISIONS, own["files"][u.DECISIONS])) as bank:
        assert len(bank.namelist()) == 8 * len(CORE) == len(set(bank.namelist()))
        for i, (entry, table, record) in enumerate(
            zip(roster, books, rows, strict=True)
        ):
            assert entry["group"] == table["group"] == record["group"] == i
            frames, vecs, _ = encode.validate(vectors, entry, table)
            assert len(record["requests"]) == 2
            q = entry["questions"]
            for j, row in enumerate(record["requests"]):
                pos = min(j, len(q) - 1)
                k = q[pos]["row"]
                result = vector_check(
                    {**row, "second": bool(j)},
                    pos,
                    entry,
                    frames,
                    vecs["picture"],
                    ranking[k],
                    replies[k],
                )
                every.update(result)
                if j < len(q):
                    new.update(result)
                    compared += 1
                else:
                    repeat += 1
            r = record["direct"]
            selected = record["requests"][0]["address"]["number"]
            with library.pdf(d.document(entry)) as pdf:
                rgb = pages.identity(library.render(pdf, selected - 1))
            direct += int(
                r["equal"]
                and r["address"]
                == dict(
                    book=None,
                    number=selected,
                    pdf=entry["sha"],
                    rgb=rgb,
                    count=len(frames.identities),
                    rank=None,
                )
                and frames.identities[selected - 1] == rgb
            )
            assert (i < 8) == ("message" in record)
            if i < 8:
                answers += int(
                    message_check(
                        bank,
                        record["message"],
                        release,
                        q[0],
                        i,
                        replies[q[0]["row"]]["arms"]["picture"],
                    )
                )
    assert compared == 112 and repeat == 16
    paper = measure(own["paper"])
    decision = (
        direct == 64
        and answers == 8
        and min(every.values()) == 128
        and min(new.values()) == 112
    )
    u.publish(
        STAGE,
        tic,
        b,
        trial=pin,
        documents=len(rows),
        requests=compared,
        repeat=repeat,
        verified=dict(new),
        all_calls=dict(every),
        same_direct=direct,
        same_answers=answers,
        paper=paper,
        cost_seconds=dict(
            cold=timing([r["requests"][0] for r in rows]),
            warm=timing([r["requests"][1] for r in rows]),
            second_question=timing(
                [
                    r["requests"][1]
                    for r, e in zip(rows, roster, strict=True)
                    if len(e["questions"]) == 2
                ]
            ),
            direct=timing([r["direct"] for r in rows]),
            answer=timing([r["message"] for r in rows[:8]]),
        ),
        parity=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
