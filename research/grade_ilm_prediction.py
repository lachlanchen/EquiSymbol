"""Paired comparisons on recorded visual answers. Draw articles, keeping all seeds together."""

from collections import defaultdict
import sys
from time import perf_counter
import numpy as np
from research import check_ilm_prediction as check, grade_stream_parallel as old
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

run = check.run
PREVIOUS = "5ffa6541bc8c08e08393e7d6b8cb01a3d75e830cc8f667c5f7f03b9bc5a536d8"
RESULT = run.fit.PUB / "result.json"
LEDGER = run.fit.PRIVATE / "outcomes.gz"
MAIN = "effect"
MODES = run.fit.task.MODES
SEEDS = run.fit.SEEDS
BOOT = 604211
DRAWS = 10000
EN = "extra/same/en"
ZH = "extra/same/zh"
DR = "development/original/zh"
DR_BOTH = "development/alternate/zh"
FORMS = "altered/forms/zh"
BIND = ("research/grade_ilm_prediction.py", *old.FILES)


def assess(docs, metrics, tests, reps=DRAWS):
    """Each column is a set of binary decisions with shape (rows, seeds)."""
    if not len(docs):
        raise ValueError("Empty sample")
    index = {}
    key = np.array([index.setdefault(v, len(index)) for v in docs])
    n = len(index)
    values = {k: np.asarray(v, dtype=np.int64) for k, v in metrics.items()}
    assert all(v.shape == (len(docs), len(SEEDS)) and np.isin(v, [0, 1]).all() for v in values.values())
    table = np.column_stack([v.sum(1) for v in values.values()])
    aggregated = np.zeros((n, table.shape[1]))
    np.add.at(aggregated, key, table)
    counts = np.bincount(key)
    rng = np.random.Generator(np.random.PCG64(BOOT))
    dr = []
    for i in range(0, reps, 512):
        k = min(512, reps - i)
        draws = rng.integers(n, size=(k, n))
        wt = np.bincount((draws + n * np.arange(k)[:, None]).ravel(), minlength=k * n).reshape(k, n)
        wt = wt.astype(np.float64)
        # Subtract integer successes before division for exact zero endpoints.
        dr.append(np.column_stack((wt @ aggregated, wt @ counts)))
    sampled = np.concatenate(dr, axis=0)
    results = {}
    byname = {name: sampled[:, i] for i, name in enumerate(values)}
    for a, b in tests:
        gap = values[a] - values[b]
        draws = (byname[a] - byname[b]) / (sampled[:, -1] * len(SEEDS))
        sign = gap.sum(1)
        results[a + "-" + b] = dict(
            mean=float(gap.mean()),
            by_seed=gap.mean(0).tolist(),
            gains=(gap > 0).sum(0).tolist(),
            losses=(gap < 0).sum(0).tolist(),
            net_gains=int(sum(sign > 0)),
            net_losses=int(sum(sign < 0)),
            ci=np.quantile(draws, [0.025, 0.975]).tolist(),
        )
    return dict(
        n=len(docs), articles=n, by_seed={k: v.sum(0).tolist() for k, v in values.items()}, tests=results
    )


def matrix(rows, mode, field="exact"):
    return np.asarray([[r["arms"][f"{mode}-{s}"][field] for s in SEEDS] for r in rows])


def contrasts():
    return [(MAIN, k) for k in MODES if k != MAIN]


def panel(rows, reps):
    values = {m: matrix(rows, m) for m in MODES}
    return assess([r["article"] for r in rows], values, contrasts(), reps)


def pair(first, other, reps):
    if not first or len(first) != len(other):
        raise ValueError("Missing original or counterpart")
    matches = {r["uid"]: r for r in other}
    if len(matches) != len(first):
        raise ValueError("Duplicated counterpart")
    refs = [matches[r["uid"]] for r in first]
    assert all(
        (r["article"], r["sizes"]) == (x["article"], x["sizes"])
        and (r["p_pixels"] == x["p_pixels"] if x["view"] == "erased" else r["q_pixels"] == x["q_pixels"])
        for r, x in zip(first, refs, strict=True)
    )
    observations = {}
    tests = []
    for m in MODES:
        a, b = matrix(first, m), matrix(refs, m)
        stable = (matrix(first, m, "left") == matrix(refs, m, "left")) & (
            matrix(first, m, "right") == matrix(refs, m, "right")
        )
        observations.update(
            {
                m: a & b,
                m + ".intact": a,
                m + ".changed": b,
                m + ".unchanged": stable,
                m + ".stable_error": stable & ~a & ~b,
                m + ".recovered": ~a & b,
                m + ".lost": a & ~b,
            }
        )
        tests.append((m + ".intact", m + ".changed"))
    return assess([r["article"] for r in first], observations, tests + contrasts(), reps)


def groups(rows):
    buckets = defaultdict(list)
    for r in rows:
        section = r["section"]
        regions = [section]
        if section == "extra":
            regions.append(r["panel"])
        if section == "development":
            regions.extend(k for k in ("screened", "article_screened") if r["exposure"][k])
        for region in regions:
            buckets["/".join((region, r["view"], r["language"]))].append(r)
    return buckets


def comparison(rows, reps=DRAWS):
    b = groups(rows)
    table = {k: panel(r, reps) for k, r in b.items()}
    pairs = {}

    def link(prefix, name, lang, changed, prefix2=None):
        key = "/".join((prefix2 or prefix, changed, lang))
        pairs[key] = pair(b["/".join((prefix, name, lang))], b[key], reps)

    for lang in ["en", "zh"]:
        link("extra", "same", lang, "erased")
        link("mixed", "mixed", lang, "erased")
        link("reserve", "same", lang, "across", "altered")
    link("reserve", "same", "zh", "forms", "altered")
    for group in ["development", "screened", "article_screened"]:
        for view in ["alternate", "erased"]:
            link(group, "original", "zh", view)
    for field, total in ((EN, 498), (ZH, 705), (DR, 606), ("mixed/mixed/en", 376), (FORMS, 176)):
        assert table[field]["n"] == total
    return table, pairs


def criteria(basic, paired):
    def one(table, field, vs="detached", margin=0.0):
        return table[field]["tests"][MAIN + "-" + vs]["ci"][0] > margin

    main = {
        "development": one(basic, DR),
        "mlqa": one(basic, ZH),
        "two_prints": one(paired, DR_BOTH),
        "english": one(basic, EN, margin=-0.03),
        "mixed_english": one(basic, "mixed/mixed/en", margin=-0.03),
        **{
            f"erase_{lang}": paired["extra/erased/" + lang]["tests"]["effect.intact-effect.changed"][
                "ci"
            ][0]
            > 0
            for lang in ("en", "zh")
        },
    }
    claim = {vs: one(basic, ZH, vs) for vs in ("whole", "displaced")}
    paired_claim = {k: one(paired, k, "same") for k in (DR_BOTH, FORMS)}
    return dict(
        main=main,
        effect=claim,
        cross_print=paired_claim,
        qualifies=all(main.values()),
        attribution=all(main.values()) and all(claim.values()),
        transfer=all(main.values()) and all(paired_claim.values()),
    )


def parent_check(rows):
    assert sha(old.RESULT) == PREVIOUS
    d = read(old.RESULT)
    assert d["freeze"] == run.SOURCE
    checks = defaultdict(int)
    for current, parent in zip(rows, load_rows(old.GRADES, d["ledger"]), strict=True):
        assert all(
            current[k] == parent[k]
            for k in ("section", "uid", "view", "language", "article", "q_pixels", "p_pixels", "sizes")
        )
        control = current["arms"]["detached-604107"]
        older = parent["arms"]["together"]
        for field in ("exact", "left", "right", "pixels"):
            checks[field] += int(control[field] == older[field])
        checks["n"] += 1
    return checks


def main(pin, auth):
    start = perf_counter()
    c = cpu()
    if not __debug__ or RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    code = {k: sha(k) for k in BIND}
    report, items = check.validate(pin, auth)
    assert sha(run.prior.FREEZE) == run.SOURCE
    data = list(old.outcomes(items, read(run.prior.FREEZE), {}))
    assert len(data) == report["requests"] == 6752
    replay = parent_check(data)
    panels, pairs = comparison(data)
    decision = criteria(panels, pairs)
    assert code == {k: sha(k) for k in BIND} and sha(run.FINAL) == pin
    ledger = save_rows(LEDGER, data)
    assert list(load_rows(LEDGER, ledger)) == data
    out = dict(
        predictions=pin,
        verified=auth,
        old=PREVIOUS,
        replay=replay,
        ledger=ledger,
        n=len(data),
        seed=BOOT,
        draws=DRAWS,
        seeds=list(SEEDS),
        code=code,
        decision=decision,
        single=panels,
        paired=pairs,
        cost=receipt(c, start),
    )
    write(RESULT, out)
    print(sha(RESULT), decision, replay, out["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
