"""Alternate two CPU reductions on the same paper, through the visible reply."""

import cProfile
import io
from statistics import median
import pstats
import sys
from time import perf_counter
import orjson
from research.scientific_reading import papers as old
from equisymbol import article, paper_projection as proj
from . import study as s, practice, inputs
from .study import c
from .practice import p, pk

PLAN = "6aa726778e1fc839ff10cfa17aedcf387b8438b3fbe257ace3e256f7b49fd87c"
CODE = [
    s.R / "projection.py",
    "equisymbol/alphabet_attention.py",
    "equisymbol/paper_projection.py",
    s.R / "inputs.py",
]


def visit(engine, path, question):
    start = perf_counter()
    book = engine.open(path)
    t = perf_counter()
    search = book.find(question)
    final = pk.pack(search, answer=True)
    finish = perf_counter()
    times = dict(index=t - start, reply=finish - t, elapsed=finish - start)
    seal = []
    for r in book.index.sources:
        if r is None:
            seal.append(None)
        else:
            seal.append((article.visual.stamp(r.visual), c.digest(r.cuts.tobytes())))
    hashes = final.record["hashes"]
    return dict(
        marks=book.meta["marks"],
        regions=len(seal),
        location=c.digest(orjson.dumps(seal)),
        record=c.digest(orjson.dumps(final.record, option=orjson.OPT_SORT_KEYS)),
        rank=c.digest(orjson.dumps(search.summary(5000), option=orjson.OPT_SORT_KEYS)),
        files=hashes,
    ), times


def main(practice_pin):
    t, b = s.begin(
        "projection",
        *practice.sources(),
        *CODE,
        c.check(s.path("practice"), practice_pin),
        c.check(s.A / "projection.md", PLAN),
        c.check(s.path("reserve"), inputs.RESERVE),
    )
    matched = s.read("practice", practice_pin)
    first = matched["cases"][0]
    entry = s.read("reserve", inputs.RESERVE)["cases"][0]
    assert entry["split"] == "train" and entry["id"] == first["paper"]
    path = s.W / (entry["arxiv"] + ".pdf")
    data = old.original("train")[1][entry["arxiv"]]["qas"][0]
    assert first["questions"][0]["question"] == c.digest(data["question_id"])
    stock = p.Reader.load()
    short = proj.project(stock)
    engines = {"original": stock, "projected": short}
    print("keys", stock.camera.system.keys.size(), flush=True)
    runs = []
    signatures = []
    reports = {}
    for n in range(4):
        for name in list(engines)[:: 1 if n % 2 == 0 else -1]:
            pr = cProfile.Profile() if n == 0 else None
            if pr is not None:
                pr.enable()
            sig, cost = visit(engines[name], path, data["question"])
            if pr is not None:
                pr.disable()
                stream = io.StringIO()
                stat = pstats.Stats(pr, stream=stream).strip_dirs()
                stat.sort_stats("cumulative").print_stats(32)
                stat.sort_stats("tottime").print_stats(32)
                text = stream.getvalue()
                print(text[:3600], flush=True)
                reports[name] = c.install(
                    s.W / (name + "-profile.txt"), lambda out: out.write(text.encode())
                )
            assert sig["files"] == first["questions"][0]["files"]
            print(n, name, cost, flush=True)
            runs.append(dict(round=n, arm=name, **cost))
            signatures.append(sig)
    identical = all(x == signatures[0] for x in signatures)
    times = {
        n: {
            k: median(r[k] for r in runs if r["round"] and r["arm"] == n)
            for k in ["index", "reply", "elapsed"]
        }
        for n in engines
    }
    speed = times["original"]["elapsed"] / times["projected"]["elapsed"]
    s.finish(
        "projection",
        t,
        b,
        practice=practice_pin,
        identity=identical,
        profiles=reports,
        runs=runs,
        warm_medians=times,
        ratio=speed,
        signature=signatures[0],
        accept=identical and speed >= 1,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
