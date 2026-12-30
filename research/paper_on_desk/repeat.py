"""Cold four-paper application replay against the completed unprojected run."""

from hashlib import sha256
import sys
from time import perf_counter
from equisymbol.paper_projection import project
from research.scientific_reading import papers
from . import study as s, practice, inputs, projection
from .practice import p, pk
from .study import c


def main(projection_pin):
    t, b = s.begin(
        "repeat",
        *practice.sources(),
        *projection.CODE,
        s.R / "repeat.py",
        c.check(s.path("projection"), projection_pin),
        c.check(s.path("reserve"), inputs.RESERVE),
        c.check(s.A / "projection.md", projection.PLAN),
    )
    prior = s.read("projection", projection_pin)
    assert prior["accept"]
    ref = s.read("practice", prior["practice"])
    b.update(c.pins([c.check(s.path("practice"), prior["practice"])]))
    registry = s.read("reserve", inputs.RESERVE)["cases"][:4]
    docs = papers.original("train")[1]
    tic = perf_counter()
    reader = project(p.Reader.load())
    restore = perf_counter() - tic
    details = []
    for r, z in zip(registry, ref["cases"], strict=True):
        assert r["split"] == "train" and r["id"] == z["paper"]
        address = s.W / (r["arxiv"] + ".pdf")
        b.update(c.pins([c.check(address, ref["bindings"][str(address)])]))
        tic = perf_counter()
        book = reader.open(address)
        elapsed = perf_counter() - tic
        assert book.meta == {
            k: v for k, v in z.items() if k not in ("paper", "index_s", "questions")
        }
        qs = []
        for q, raw, k in zip(
            z["questions"], docs[r["arxiv"]]["qas"], r["questions"], strict=True
        ):
            assert q["question"] == k == c.digest(raw["question_id"])
            tic = perf_counter()
            answer = pk.pack(book.find(raw["question"]), answer=True)
            sz = perf_counter() - tic
            stamps = {
                key: sha256(data).hexdigest() for key, data in answer.files.items()
            }
            assert stamps == q["files"] == answer.record["hashes"]
            assert (answer.record["reply"] is not None) == q["success"]
            qs.append(dict(key=k, seconds=sz, original=q["seconds"], files=len(stamps)))
            del answer
        details.append(
            dict(id=r["id"], original=z["index_s"], seconds=elapsed, questions=qs)
        )
        print(
            r["ordinal"],
            round(elapsed, 3),
            round(z["index_s"] / elapsed, 3),
            flush=True,
        )
        del book
    questions = [q for record in details for q in record["questions"]]
    assert len(questions) == ref["requests"] == 15
    summary = {}
    for k in ["seconds", "original"]:
        index = sum(r[k] for r in details)
        replies = sum(q[k] for q in questions)
        summary[k] = dict(index=index, replies=replies, total=index + replies)
    ratio = summary["original"]["total"] / summary["seconds"]["total"]
    s.finish(
        "repeat",
        t,
        b,
        matched_files=sum(q["files"] for q in questions),
        cases=details,
        questions=len(questions),
        load_s=restore,
        totals=summary,
        ratio=ratio,
        accept=ratio > 1 and prior["accept"],
        projection=projection_pin,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
