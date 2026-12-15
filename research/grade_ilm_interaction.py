"""Paired question dependence and general text retention with cluster uncertainty."""

from collections import defaultdict
from time import perf_counter
import sys
import numpy as np
from research import check_ilm_interaction as audit, grade_external_drawing as prior
from research.ilm_biography_data import check, pack, unpack, sha, write

emission = audit.emission
ARMS = emission.ARMS
RESULT = emission.PUBLIC / "result.json"


def meets(paired):
    base = paired["detached"]
    return bool(
        all(base[k]["lower"] > 0 for k in ("adjusted", "pictures"))
        and base["text"]["lower"] > -0.03
        and base["complete"]["delta"] >= 0
        and all(paired[k]["adjusted"]["lower"] > 0 for k in ("displaced", "whole"))
    )


def summarize(rows, seed):
    pages = defaultdict(list)
    for r in rows:
        pages[r["group"]].append(r)
    n = len(pages)
    clusters = []
    scores = defaultdict(list)
    names = ARMS
    for p in pages.values():
        check(len(p) == 18 and len({r["cluster"] for r in p}) == 1, "one family")
        clusters.append(p[0]["cluster"])
        series = {
            "text": [r for r in p if r["mode"] == "original"],
            "pictures": [r for r in p if r["mode"] == "four" and not r["blank"]],
            "erased": [r for r in p if r["blank"]],
        }
        for field, trial in series.items():
            check(len(trial) == (2 if field == "text" else 8), "all rotations")
            for k in names:
                scores[k, field].append(prior.page_score(trial, k))

    def vector(k, field, metric="exact"):
        return np.array([y[metric] for y in scores[k, field]])

    totals = {}
    changes = {}
    for k in names:
        t = {}
        for v in ("pictures", "text", "erased"):
            t[v] = {
                m: int(vector(k, v, m).sum())
                for m in (
                    "exact",
                    "start",
                    "width",
                    "complete",
                    "none",
                    "pairs",
                    "partial",
                    "same_address",
                )
            }
        t["adjusted"] = int(t["pictures"]["exact"] - t["erased"]["exact"])
        totals[k] = t
        changes[k] = dict(
            pictures=vector(k, "pictures") / 8,
            erased=vector(k, "erased") / 8,
            text=vector(k, "text") / 2,
            complete=vector(k, "pictures", "complete"),
            pairs=vector(k, "pictures", "pairs") / 4,
        )
        changes[k]["adjusted"] = changes[k]["pictures"] - changes[k]["erased"]

    take = n >= 24 and len(set(clusters)) > 1
    paired = {}
    for name in names:
        if name == "interaction":
            continue
        delta = {k: changes["interaction"][k] - v for k, v in changes[name].items()}
        draws = prior.contrasts(np.column_stack(list(delta.values())), clusters, seed)
        paired[name] = {
            k: dict(
                gain=int((delta[k] > 0).sum()),
                loss=int((delta[k] < 0).sum()),
                delta=float(y[0]),
                lower=float(y[1]) if take else None,
                upper=float(y[2]) if take else None,
            )
            for k, y in zip(delta, draws, strict=True)
        }
    return dict(
        articles=n,
        clusters=len(set(clusters)),
        totals=totals,
        paired=paired,
        seed=seed,
        qualified=take,
        eligible=bool(take and meets(paired)),
    )


def main(pin, verified):
    start = perf_counter()
    owner = audit.prev.cpu()
    folder = emission.fit.PRIVATE
    table = folder / "scores.gz"
    check(not RESULT.exists() and not table.exists(), "new assessment")
    release = audit.verified(pin, verified)
    records = []
    results = {}
    for key in emission.PINS:
        batch = list(emission.bench.score_rows(emission, key, release))
        for lang, seed in prior.SEEDS[key].items():
            panel = summarize([r for r in batch if r["lang"] == lang], seed)
            results[key + "/" + lang] = panel
        records.extend(dict(collection=key, **r) for r in batch)
    pack(table, records)
    check(list(unpack(table)) == records and len(records) == 4608, "recorded")
    cost = audit.prev.receipt(owner, start)
    ok = all(results[k]["eligible"] for k in ("drop/en", "external/zh"))
    write(
        RESULT,
        dict(
            freeze=pin,
            audit=verified,
            references=emission.PINS,
            scoring=sha(prior.__file__),
            code=sha(__file__),
            paired=results,
            eligible=ok,
            scores=sha(table),
            draws=10000,
            cost=cost,
        ),
    )
    print(sha(RESULT), ok, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
