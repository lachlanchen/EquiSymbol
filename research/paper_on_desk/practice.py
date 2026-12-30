"""Early operational check restricted to the four engineering PDFs."""

from time import perf_counter
import sys
from hashlib import sha256
from research.scientific_reading import papers as old
from research.scientific_reading import study as org
from equisymbol import paper_reader as p, paper_packets as pk
from . import study as s
from .study import c

FILES = [
    f"equisymbol/{k}.py"
    for k in (
        "paper_reader",
        "paper_packets",
        "page_paragraphs",
        "paper_index",
        "paper_routes",
        "visual_terms",
        "article",
        "turn_reader",
        "page_reflow",
        "page_flow",
        "visible_reply",
        "document_eye/library",
        "document_eye/runtime",
        "visual_dialogue/print_run",
    )
]


def sources():
    return [
        *FILES,
        s.R / "practice.py",
        org.R / "study.py",
        org.R / "papers.py",
        "tools/ilm-paper",
        c.check(org.W / "match.safetensors", p.MATCH),
        c.check(c.HOME / "marked-evidence/root/reader.json", p.ROOT),
        c.check(org.path("check"), s.CHECK),
    ]


def main(pin):
    t, b = s.begin(
        "practice",
        *sources(),
        c.check(s.path("reserve"), pin),
        c.check(org.ARCHIVE, org.SOURCE),
    )
    records = s.read("reserve", pin)["cases"][:4]
    assert [r["ordinal"] for r in records] == list(range(4)) and all(
        r["split"] == "train" for r in records
    )
    docs = old.original("train")[1]
    start = perf_counter()
    reader = p.Reader.load()
    load = perf_counter() - start
    print("load", load, flush=True)
    details = []
    n = 0
    for e in records:
        file = s.W / (e["arxiv"] + ".pdf")
        rec = s.W / ("call-%02d.json" % e["ordinal"])
        v = c.read(rec)
        assert (
            v["id"] == e["id"]
            and v["outcome"] == 200
            and v["size"] == file.stat().st_size
            and file.name == v["file"]
        )
        b.update(c.pins([file, rec]))
        tic = perf_counter()
        book = reader.open(file)
        elapsed = perf_counter() - tic
        log = dict(paper=e["id"], index_s=elapsed, **book.meta, questions=[])
        print(
            "doc",
            e["ordinal"],
            elapsed,
            log["fields"],
            log["lost"],
            log["marks"],
            flush=True,
        )
        for q, k in zip(docs[e["arxiv"]]["qas"], e["questions"], strict=True):
            assert c.digest(q["question_id"]) == k
            tic = perf_counter()
            prompt = q["question"]
            search = book.find(prompt)
            out = pk.pack(search, answer=True)
            assert len(out.record["hits"]) == 5
            stamps = {k: sha256(v).hexdigest() for k, v in out.files.items()}
            assert stamps == out.record["hashes"]
            for j, r in enumerate(search.ranked[:5]):
                mask = book.addresses[r.location]
                orig = book.index.sources[r.location]
                if orig.cuts is not None:
                    from radial.stream_folio import png

                    assert out.files[f"result-{j+1}.png"] == png(orig.original)
                    assert orig.original.size == (
                        mask.rectangle[2] - mask.rectangle[0],
                        mask.rectangle[3] - mask.rectangle[1],
                    )
            row = dict(
                question=k,
                files=stamps,
                seconds=perf_counter() - tic,
                success=out.record["reply"] is not None,
            )
            if n == 0:
                for kind, data in [
                    ("ids", out.record["question"]["symbols"]),
                    ("glyph", out.files["question.eqg"]),
                ]:
                    if data:
                        assert pk.pack(book.find(data), answer=True).files == out.files
                        row[kind] = True
                subset = reader.open(file, first=1, last=1)
                assert subset.meta["sheets"] == log["sheets"][:1]
                for i, r in enumerate(subset.index.sources):
                    assert (
                        r is None and book.index.sources[i] is None
                    ) or r.visual == book.index.sources[i].visual
                del subset
            log["questions"].append(row)
            n += 1
            print("q", n, row["success"], row["seconds"], flush=True)
            del out, search
        details.append(log)
        del book
    assert n == 15
    s.finish(
        "practice",
        t,
        b,
        load_s=load,
        cases=details,
        requests=n,
        read=sum(q["success"] for d in details for q in d["questions"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
