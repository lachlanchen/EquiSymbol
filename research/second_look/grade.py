"""All eight readings of one article form the primary unit."""

import sys
from itertools import product
from collections import defaultdict
import numpy as np

from research.visual_dialogue import common as c
from research.printed_language import grade as prior
from research.twin_print import pairs, draw
from research.spacing_transfer import grade as flow
from . import study as s, seal, prints

ROWS = s.W / "marks.jsonl.gz"
LOCATION = s.W / "locations.jsonl.gz"
PLACES = ("end", "first")


def keyed(meta):
    data = s.base.read("pairs", meta["course"])

    def read(path):
        return c.consume(path, data["files"][path.name])

    samples = list(zip(read(pairs.RESERVED), read(pairs.ANSWERS), strict=True))
    assert len(samples) == 96
    for i, (row, key) in enumerate(samples):
        assert row["id"] == key["id"] and row["ordinal"] == i
        for q, a in zip(row["examples"], key["answers"], strict=True):
            assert q["source"] == a["source"]
            assert row["passage"][a["offset"] :].startswith(a["answer"]) and a["answer"]
    return samples


def location(sample, place, face):
    passage = sample["passage"]
    qs = [x["question"] for x in sample["examples"]]
    if place == "end":
        pages = [draw.page(passage, q, face) for q in qs]
        heights = [p.height for p in pages]
    else:
        pages = [prints.fields(passage, q, face)[1] for q in qs]
        heights = [
            x.height + prints.fields(passage, q, face)[0].height
            for x, q in zip(pages, qs, strict=True)
        ]
    mask = prints.change(prints.aligned(pages))
    for j, height in enumerate(heights):
        z = np.zeros(height, dtype=bool)
        n = min(len(mask), height, pages[j].height)
        z[:n] = mask[:n]
        yield z


def geometry(samples, rows):
    by = {
        (r["article"], r["place"], r["layout"], r["question"], r["view"]): r
        for r in rows
        if r["panel"] == "reserved"
    }
    for i, (sample, _) in enumerate(samples):
        for place, face in product(PLACES, draw.LAYOUTS):
            for q, mask in enumerate(location(sample, place, face)):
                key = i, place, face, q

                def hits(view):
                    top = by[key + (view,)]["pos"]
                    return int(mask[top : top + 96].sum())

                yield dict(
                    article=i,
                    place=place,
                    layout=face,
                    question=q,
                    rows=int(mask.sum()),
                    predicted=hits("predicted"),
                    last=hits("last"),
                    oracle=int(
                        np.convolve(
                            mask.astype(int),
                            np.ones(min(96, len(mask)), dtype=int),
                            mode="valid",
                        ).max()
                    ),
                )


def older(meta):
    report = flow.s.read("recount", meta["flow"])
    score = flow.s.read("result", report["result"])
    index = {}
    for r in c.consume(flow.LEDGER, score["ledger"]):
        if r["arm"] in ("plane", "original") and r["view"] == "flow":
            index[r["arm"], r["article"], r["q"], r["face"]] = r
    assert len(index) == 768
    return index


def measure(rows, targets, old):
    for r in rows:
        if r["panel"] != "reserved":
            continue
        i, j, face = r["article"], r["question"], r["layout"]
        a, k = targets[i]
        assert a["id"] == r["id"]
        stop = r["stop"] in c.STOP
        ok = stop and r["clear"] and r["size"] <= 128
        correct = ok and prior.normalized(r["answer"]) == prior.normalized(
            k["answers"][j]["answer"]
        )
        yield dict(
            article=i,
            question=j,
            layout=face,
            place=r["place"],
            view=r["view"],
            packet=r["packet"],
            exact=correct,
            eligible=ok,
            natural=stop,
            clear=r["clear"],
            same_packet_as_prior=r["pos"] is not None
            and r["place"] == "end"
            and old["plane", i, j, face]["packet"] == r["packet"],
        )


def legacy(meta, rows):
    audit = prior.s.read("recount", meta["pilot"])
    old = prior.s.read("result", audit["result"])
    _, archived, votes, pool = prior.load(old["review"])
    marks = prior.evaluate(
        [dict(r, case=r["id"], arm="plane") for r in rows if r["panel"] == "pilot"],
        None,
        pool,
    )
    frozen = [r for r in archived if r["arm"] == "plane" and "__book_" in r["case"]]
    books = prior.evaluate(frozen, votes, pool)
    assert len(books) == 24 and len(marks) == 192
    groups = defaultdict(list)
    for r in marks + books:
        name = "book" if r["task"] == "book" else r["layout"]
        groups[name + "/" + r["view"]].append(r)
    summary = {k: prior.summary(v) for k, v in groups.items()}
    for name in ("book/normal", "book/prefix_blank"):
        assert summary[name] == old["groups"]["plane"][name]
    return dict(
        scores=summary,
        decision=prior.decision(summary),
        book_result=audit["result"],
        reused=len(books),
    )


def vectors(flags):
    index = {
        (r["article"], r["view"], r["place"], r["layout"], r["question"]): r
        for r in flags
    }
    assert len(index) == len(flags) == 2304
    scores = {}
    arrays = {}
    for view in s.MODES:

        def col(field):
            return np.array(
                [
                    index[i, view, p, face, q][field]
                    for i, p, face, q in product(
                        range(96), PLACES, draw.LAYOUTS, range(2)
                    )
                ]
            ).reshape(96, 2, 2, 2)

        a = col("exact")
        arrays[view] = a.astype(float)
        scores[view] = dict(
            eight=int(a.all((1, 2, 3)).sum()),
            correct=int(a.sum()),
            clear=int(col("clear").sum()),
            caps=int((~col("natural")).sum()),
            by={
                p: dict(
                    four=int(a[:, i].all((1, 2)).sum()),
                    **{
                        face: dict(
                            hits=int(a[:, i, j].sum()),
                            pairs=int(a[:, i, j].all(1).sum()),
                        )
                        for j, face in enumerate(draw.LAYOUTS)
                    },
                )
                for i, p in enumerate(PLACES)
            },
        )
    return scores, arrays


def trial(flags, old):
    scores, data = vectors(flags)
    b = data["predicted"]
    idx = np.random.Generator(np.random.PCG64(s.SEED)).integers(96, size=(10000, 96))

    def contrast(x, y):
        z = x.astype(float) - y
        lo, hi = np.percentile(z[idx].mean(1), [2.5, 97.5])
        return dict(
            delta=float(z.mean()),
            lower=float(lo),
            upper=float(hi),
            gains=int((z > 0).sum()),
            losses=int((z < 0).sum()),
        )

    obs = {}
    for k in ("full", "last"):
        a = data[k]
        obs[k + "/eight"] = contrast(b.all((1, 2, 3)), a.all((1, 2, 3)).astype(float))
        obs[k + "/end"] = contrast(b[:, 0].mean((1, 2)), a[:, 0].mean((1, 2)))
    for name in ("original", "plane"):
        earlier = np.array(
            [
                old[name, i, q, face]["exact"]
                for i, face, q in product(range(96), draw.LAYOUTS, range(2))
            ],
            float,
        ).reshape(96, 2, 2)
        if name == "plane":
            assert np.array_equal(earlier, data["full"][:, 0])
        obs["flow-" + name + "/end"] = contrast(
            b[:, 0].mean((1, 2)), earlier.mean((1, 2))
        )
    passed = (
        all(obs[k + "/eight"]["lower"] > 0 for k in ("full", "last"))
        and obs["full/end"]["lower"] > -0.05
    )
    return dict(scores=scores, intervals=obs, passed=passed)


def main(pin):
    tick = s.begin("result")
    records, meta, frozen = seal.read(pin)
    targets = keyed(meta)
    old = older(meta)
    flags = list(measure(records, targets, old))
    previous = legacy(meta, records)
    state = trial(flags, old)
    positions = list(geometry(targets, records))
    coords = {
        p: {
            k: sum(z[k] for z in positions if z["place"] == p)
            for k in ("rows", "predicted", "last", "oracle")
        }
        for p in PLACES
    }
    table = {
        (r["article"], r["question"], r["layout"]): r["packet"]
        for r in flags
        if r["view"] == "full" and r["place"] == "end"
    }
    identical = sum(old[("plane",) + k]["packet"] == v for k, v in table.items())
    assert identical == len(table) == 384 and len(positions) == 768
    bound = frozen["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        prior.s.path("result"),
        flow.s.path("result"),
        flow.s.path("recount"),
        prior.s.path("recount"),
        "research/printed_language/grade.py",
        "research/spacing_transfer/grade.py",
    )
    print(state["scores"], state["intervals"], previous["decision"], flush=True)
    s.publish(
        "result",
        tick,
        bound,
        sealed=pin,
        coverage=coords,
        locations=c.rows(LOCATION, positions),
        grades=c.rows(ROWS, flags),
        earlier_identical=identical,
        seed=s.SEED,
        draws=10000,
        evaluated=state,
        pilot=previous,
        eligible=state["passed"] and previous["decision"]["passed"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
