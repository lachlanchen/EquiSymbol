"""The identifiable part of a swapped consultation. No model generation or key selection."""

from collections import Counter
from time import perf_counter
import sys
import numpy as np

from research import emit_stream_dialogue as trial
from research import grade_stream_dialogue as scored
from research import audit_stream_dialogue as audited
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write

SCOPE = scored.RESULT.parent / "addresses"
PLAN = "600dfc8c7ecebbf1b7d6d68a9657f61f59a6901aefd6efc8a72ee47d4e013372"
OUT = SCOPE / "composition.json"
LOOKUP = ("compact", "common")
LANG = ("en", "zh")
SEED = 849001


def identify(h, w):
    a, b = np.asarray(h), np.asarray(w)
    assert a.shape == b.shape and a.size and a.dtype == b.dtype == bool
    return dict(
        n=a.size,
        complete=int((a & b).sum()),
        address_only_failure=int((~a & b).sum()),
        writing_only_failure=int((a & ~b).sum()),
        joint_failure=int((~a & ~b).sum()),
        ideal_address=int(b.sum()),
        addressed=int(a.sum()),
    )


def paired(x, y, draws):
    z = np.array(x, float) - np.array(y, float)
    assert z.ndim == 1
    return dict(
        n=int(z.size),
        first=float(np.mean(x)),
        second=float(np.mean(y)),
        delta=float(z.mean()),
        gains=int((z > 0).sum()),
        losses=int((z < 0).sum()),
        ci=np.quantile(z[draws].mean(1), [0.025, 0.975]).tolist(),
    )


def table(x, y):
    return dict(questions=identify(x, y), both_orders=identify(x.all(-1), y.all(-1)))


def compose(hits, works, draws):
    by_reader = {}
    rates = {}
    for route, addressed in hits.items():
        by_reader[route] = {lang: table(addressed[:, z], works[:, z]) for z, lang in enumerate(LANG)}
        by_reader[route]["both_languages"] = identify(addressed.all((1, 2)), works.all((1, 2)))
        rates[route] = (addressed & works).all(-1)
    base, with_partner = [rates[k] for k in LOOKUP]
    deltas = {lang: paired(base[:, z], with_partner[:, z], draws) for z, lang in enumerate(LANG)}
    deltas["both_languages"] = paired(base.all(1), with_partner.all(1), draws)
    deltas["language_mean"] = paired(base.mean(1), with_partner.mean(1), draws)
    return dict(attribution=by_reader, compact_minus_common=deltas)


def times(rows):
    if not rows:
        return dict(n=0, tokens=0, seconds=0.0)
    sec = np.array([r["seconds"] for r in rows])
    a = np.array([len(r["actions"]) for r in rows])
    assert np.all(np.isfinite(sec)) and np.all(sec > 0) and np.all(a > 0)
    return dict(
        n=int(len(sec)),
        seconds=float(sec.sum()),
        mean=float(sec.mean()),
        tokens=int(a.sum()),
        actions_per_second=float(a.sum() / sec.sum()),
        seconds_p05_p50_p95=np.percentile(sec, [5, 50, 95]).tolist(),
        actions_p05_p50_p95=np.percentile(a, [5, 50, 95]).tolist(),
        stops=Counter(r["stop"] for r in rows),
    )


def clock(visits, book):
    report = {}
    details = book["seconds"]
    for role in (*LOOKUP, "fallback"):
        rows = (
            [v["common"]["fallback"] for v in visits if "fallback" in v["common"]]
            if role == "fallback"
            else [v[role] for v in visits]
        )
        item = times(rows)
        assert abs(item["seconds"] - details.get(role, 0.0)) < 1.0e-5
        if role != "fallback":
            assert item["tokens"] == book["calls"][role + "_actions"]
            item["returns"] = dict(
                Counter(
                    "found" if x["record"] is not None else "unlisted" if x["key"] else "unavailable"
                    for x in rows
                )
            )
        else:
            assert item["n"] == book["calls"].get(role, 0)
        report[role] = item
    report["overhead"] = dict(
        load=book["load"],
        assembly=details["assemble"],
        extra=details.get("additional_page_assembly", 0.0),
        wall=book["cost"]["wall_seconds"],
    )
    return report


def data(result, pin, freeze):
    if (
        not __debug__
        or not result
        or not pin
        or sha(scored.RESULT) != result
        or sha(audited.CHECK) != pin
    ):
        raise ValueError("Authenticated primary study and independent recount required")
    core = read(scored.RESULT)
    review = read(audited.CHECK)
    assert review["result"] == result and review["outputs"] == freeze == core["freeze"]
    assert sha(audited.__file__) == review["implementation"]
    assert core["bindings"] == scored.signed()
    questions, roster, visits = trial.opened(freeze)
    tags = {}
    for row in load_rows(scored.PRIVATE / "articles.jsonl.gz", core["ledgers"]["grades"]):
        key = row["arm"], row["layout"], row["example"]
        assert (
            key not in tags and row["index"] * 4 + row["language"] * 2 + row["reverse"] == row["example"]
        )
        tags[key] = row
    assert len(visits) == 1024 == len(questions) and len(tags) == 17408
    stamp = read(trial.SEAL)["consultations"]
    assert stamp == sha(trial.lookup.INFO)
    stats = clock(visits, read(trial.lookup.INFO))
    return tags, roster, visits, stats, stamp


def main(result, pin, freeze):
    start = perf_counter()
    cg = scored.sheets.cpu()
    if OUT.exists() or sha(SCOPE / "plan.md") != PLAN:
        raise ValueError("Invalid plan or result")
    rows, roster, visits, elapsed, stamp = data(result, pin, freeze)
    n = len(visits)
    hits = {k: np.zeros(n, dtype=bool) for k in LOOKUP}
    verified = 0
    for i, v in enumerate(visits):
        supplied = roster[3 * i]
        assert v["question"] == supplied["question"] and supplied["layout"] == "intact"
        for name in LOOKUP:
            chosen = v[name]
            h = hits[name][i] = chosen["record"] == supplied["record"]
            if h:
                assert chosen["projection"] == 3 * i
            for model in trial.ARMS if name == "common" else ("native",):
                actual = rows[model, name, i]
                given = rows[model, "intact", i]
                assert given["projection"] == 3 * i and given["record"] == supplied["record"]
                if h:
                    assert actual["projection"] == given["projection"]
                assert h == actual["grade"]["entry"]
                for k in ("main", "full_statement"):
                    assert actual["grade"][k] == bool(h and given["grade"][k])
                    verified += 1
    assert verified == 10240
    index = np.arange(n // 4)
    masks = {"all": index}
    origin = np.array([rows["native", "intact", int(4 * j)]["source"] for j in index])
    for source in sorted(set(origin)):
        masks[str(source)] = index[origin == source]
    assert sum(len(i) for k, i in masks.items() if k != "all") == len(index)
    reports = {}
    for subset, ids in masks.items():
        pick = {k: mask.reshape(-1, 2, 2)[ids] for k, mask in hits.items()}
        draws = np.random.Generator(np.random.PCG64(SEED)).integers(len(ids), size=(10000, len(ids)))
        summary = {}
        for mode in trial.ARMS:
            summary[mode] = {}
            for k in ("main", "full_statement"):
                passed = np.array([rows[mode, "intact", i]["grade"][k] for i in range(n)]).reshape(
                    -1, 2, 2
                )
                summary[mode][k] = compose(pick, passed[ids], draws)
        reports[subset] = summary
    write(
        OUT,
        dict(
            registration=PLAN,
            code=sha(__file__),
            primary=result,
            audit=pin,
            release=freeze,
            consultations=stamp,
            check=verified,
            seed=SEED,
            elapsed=elapsed,
            writer=reports,
            cost=scored.sheets.receipt(cg, start),
        ),
    )
    print(sha(OUT), elapsed, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
