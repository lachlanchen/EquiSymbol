"""Rank fresh visible marks on each complete document."""

from collections import Counter
from time import perf_counter as clock
import sys
import pymupdf
import torch
from equisymbol import visible_book as v
from . import study as s
from .study import c, d


def inputs():
    return [
        "equisymbol/" + name + ".py"
        for name in (
            "article",
            "visual_terms",
            "visible_pdf",
            "paper_routes",
            "paper_index",
        )
    ]


def main(pin):
    assert pin == s.PLAN
    t, b = s.start("rank", s.R / "rank.py", *inputs())
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    start = clock()
    net = v.load()
    loaded = clock() - start
    counts = Counter()
    costs = Counter()
    states = Counter()
    rows = []
    for record in s.sources():
        n = record["group"]
        start = clock()
        data = d.document(record).read_bytes()
        assert len(data) == record["bytes"] and c.digest(data) == record["sha"]
        idx = v.Index.build(data)
        opened = clock() - start
        assert len(idx.headers) == record["count"]
        summary = idx.summary()
        states.update(summary["status"])
        for k in ("pages", "searched", "windows", "positions", "truncated"):
            counts[k] += summary[k]
        if len(data) > 16 << 20:
            counts["above_ui"] += 1
        queries = []
        for q in record["questions"]:
            start = clock()
            answers = idx.ask(net, q["text"])
            elapsed = clock() - start
            costs["query"] += elapsed
            assert all(len(a) == summary["searched"] for a in answers.values())
            queries.append(
                dict(row=q["row"], ink=q["ink"], seconds=elapsed, ranks=answers)
            )
            counts["questions"] += 1
        rows.append(
            dict(
                group=n,
                summary=summary,
                headers=idx.headers,
                queries=queries,
                index_seconds=opened,
            )
        )
        costs["index"] += opened
        print(n, len(idx.headers), summary["searched"], round(opened, 2), flush=True)
        del idx, data
    assert counts["questions"] == 112 and len(rows) == 64 and counts["pages"] == 3645
    s.end(
        "rank",
        t,
        b,
        ranks=c.rows(s.RANKS, rows),
        documents=len(rows),
        counts=counts,
        status=states,
        seconds=costs,
        restore=loaded,
        weights=v.WEIGHTS,
        parameters=sum(p.numel() for p in net.parameters()),
        projection=pymupdf.VersionBind,
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
