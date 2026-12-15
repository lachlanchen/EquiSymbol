"""Paired estimates. Reuse every page and every prior maximum-loss reply unchanged."""

from __future__ import annotations
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from time import perf_counter
import sys
import numpy as np

from research import check_ilm_contest as audit, grade_external_drawing as prior
from research.ilm_biography_data import check, pack, unpack, sha, read, write

emission = audit.emission
ARMS = emission.ARMS
BENCH = {
    "external": "7b9752f95ba1780abee8b65b2380a342556d2be5aeff85cbeb204a11caff0924",
    "drop": "e2fc893a576e6bf7850335cacdf8f343a274476440852a009e65febcf75f1c8f",
}
RESULT = emission.PUBLIC / "result.json"


def score_rows(key, release):
    data, report, root, answers = emission.saved(key, release)
    source = data.checked(emission.PINS[key])
    docs = list(prior.audit.records(data, source, "addresses.gz"))
    assigned = prior.audit.records(data, source, "answers.gz")
    with ExitStack() as stack:
        files = {k: stack.enter_context((root / (k + ".logits")).open("rb")) for k in ARMS}
        for row, truth in zip(answers, assigned, strict=True):
            check(row["index"] == truth["index"], "answer order")
            left, end = truth["start"], truth["end"]
            page = docs[truth["group"]]
            fields = {k: truth[k] for k in ("index", "group", "mode", "turn", "lang", "slot", "blank")}
            scores = {}
            for k in ARMS:
                raw = files[k].read(row["sizes"][1] * 96 * 4)
                check(row["scores"][k] == sha256(raw).hexdigest(), "scores")
                z = np.frombuffer(raw, "<f4").reshape(-1, 96)
                ans = row["arms"][k]
                g = prior.outcomes(ans, left, end, z)
                scores[k] = {**g, "left": ans["left"], "right": ans["right"], "sha": ans["sha256"]}
            yield {**fields, "cluster": page["cluster"], "scores": scores}
        check(all(not f.read(1) for f in files.values()), "all arrays")


def join(key, release):
    dataset = emission.SESSIONS[key]
    summary = dataset.PUBLIC / "result.json"
    check(sha(summary) == BENCH[key] and read(summary)["code"] == sha(prior.__file__), "old scores")
    fields = dataset.PRIVATE / "grades.gz"
    check(sha(fields) == read(summary)["metrics"], "unchanged cases")
    for now, old in zip(score_rows(key, release), unpack(fields), strict=True):
        check(set(now) == set(old) and all(now[k] == old[k] for k in now if k != "scores"), "alignment")
        now["scores"]["worst"] = old["scores"]["worst"]
        yield now


def summarize(rows, seed):
    pages = defaultdict(list)
    for r in rows:
        pages[r["group"]].append(r)
    n = len(pages)
    clusters = []
    scores = defaultdict(list)
    names = (*ARMS, "worst")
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
    delta = {k: changes["four"][k] - v for k, v in changes["two"].items()}
    draws = prior.contrasts(np.column_stack(list(delta.values())), clusters, seed)
    take = n >= 24 and len(set(clusters)) > 1
    paired = {
        k: dict(
            gain=int(sum(delta[k] > 0)),
            loss=int(sum(delta[k] < 0)),
            delta=float(y[0]),
            lower=float(y[1]) if take else None,
            upper=float(y[2]) if take else None,
        )
        for k, y in zip(delta, draws, strict=True)
    }
    eligible = (
        take
        and all(paired[k]["lower"] > 0 for k in ("adjusted", "pictures"))
        and paired["text"]["lower"] > -0.03
        and paired["complete"]["delta"] >= 0
        and totals["four"]["pictures"]["exact"] > totals["worst"]["pictures"]["exact"]
    )
    return dict(
        articles=n,
        clusters=len(set(clusters)),
        totals=totals,
        paired=paired,
        seed=seed,
        qualified=take,
        eligible=bool(eligible),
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
    for key in BENCH:
        batch = list(join(key, release))
        for lang, seed in prior.SEEDS[key].items():
            panel = summarize([r for r in batch if r["lang"] == lang], seed)
            old = read(emission.SESSIONS[key].PUBLIC / "result.json")["by_language"][lang]
            check(
                old["pages"] == panel["articles"] and old["clusters"] == panel["clusters"],
                "prior enrollment",
            )
            for v in ("pictures", "text", "erased"):
                check(
                    all(
                        old["metrics"][v]["worst"][m] == count
                        for m, count in panel["totals"]["worst"][v].items()
                    ),
                    "old grade",
                )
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
            callbacks=BENCH,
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
