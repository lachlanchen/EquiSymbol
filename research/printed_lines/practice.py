"""Engineering readback on four training papers only."""

from collections import Counter
import sys
from time import perf_counter
import torch
from rapidfuzz.distance import Levenshtein
from research.paper_on_desk import study as ps, inputs, mapping as geo
from research.scientific_reading import study as sc, papers
from equisymbol import (
    printed_paper,
    paper_packets as pk,
    line_capture as lc,
    paper_reader as p,
)
from . import study as s, sources
from .study import c
from . import diagnostics as diag


def main(pin):
    t, b = s.begin(
        "practice",
        *sources.sources(),
        s.R / "practice.py",
        s.R / "diagnostics.py",
        ps.R / "mapping.py",
        c.check(sc.ARCHIVE, sc.SOURCE),
        c.check(s.path("fit-check"), pin),
        gpu=True,
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    board = s.energy.energy()
    start = perf_counter()
    base = p.Reader.load(device="cuda:0", graphs=True)
    rows = ps.read("reserve", inputs.RESERVE)["cases"][:4]
    assert all(v["split"] == "train" for v in rows)
    docs = papers.original("train")[1]
    allresults = {}
    for name in ("lines", "predict"):
        path, sha = sources.assets(pin, name)
        cam = lc.Camera.load(path, sha, "cuda:0")
        reader = printed_paper.Reader(base, cam)
        results = []
        sums = Counter()
        elapsed = perf_counter()
        for j, e in enumerate(rows):
            file = ps.W / (e["arxiv"] + ".pdf")
            rec = ps.W / ("call-%02d.json" % e["ordinal"])
            v = c.read(rec)
            assert v["id"] == e["id"] and v["outcome"] == 200 and file.name == v["file"]
            b.update(c.pins([file, rec]))
            inspected = []

            def trace(addr, block):
                if not block.reading:
                    return
                for i, (rect, cuts) in enumerate(block.lines):
                    if lc.diagnostic(addr, [r for r, z in block.lines], i):
                        inspected.append((addr, rect, cuts))

            tic = perf_counter()
            book = reader.open(file, trace=trace)
            index = perf_counter() - tic
            samples = []
            for k, q in enumerate(docs[e["arxiv"]]["qas"]):
                prompt = q["question"]
                assert c.digest(q["question_id"]) == e["questions"][k]
                search = book.find(prompt)
                out = pk.pack(search, answer=True)
                assert len(out.record["hits"]) == 5
                assert out.record["hashes"] == {
                    k: c.digest(z) for k, z in out.files.items()
                }
                if j == k == 0:
                    for extra in (
                        out.files["question.eqg"],
                        out.record["question"]["symbols"],
                    ):
                        if extra:
                            assert (
                                pk.pack(book.find(extra), answer=True).files
                                == out.files
                            )
                response = out.record["reply"]
                samples.append(
                    dict(
                        key=e["questions"][k],
                        reply=response is not None,
                        packets=len(out.files),
                    )
                )
                sums["reply"] += int(response is not None)
                sums["questions"] += 1
            planes = list(geo.index(file, book.meta["sheets"]))
            measured = Counter()
            for addr, rect, cuts in inspected:
                pinned = diag.absolute(addr.rectangle, rect)
                text = diag.written(planes[addr.page - 1], pinned)
                if not text:
                    continue
                actual = diag.named(cuts)
                measured["edits"] += Levenshtein.distance(text, actual)
                measured["letters"] += len(text)
                measured["rows"] += 1
                measured["exact"] += int(text == actual)
                if measured["rows"] == 32:
                    break
            sums.update(measured)
            for key in ("marks", "segments", "lost", "pages"):
                sums[key] += book.meta[key]
            results.append(dict(index=index, stats=dict(measured), examples=samples))
            print(name, j, index, dict(sums), flush=True)
            del book, search
        assert len(results) == 4 and sums["questions"] == 15 and sums["reply"] > 0
        allresults[name] = dict(
            seconds=perf_counter() - elapsed, files=results, counts=dict(sums)
        )
        del reader, cam
    s.finish(
        "practice",
        t,
        b,
        board=board,
        release=pin,
        arms=allresults,
        elapsed=perf_counter() - start,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
