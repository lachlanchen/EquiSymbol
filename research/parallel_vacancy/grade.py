"""Question- and article-paired evaluation, including every failed turn."""

import sys
from time import perf_counter
import numpy as np
from research.visual_evidence import stats
from research.stream_exam_kit import load_rows, save_rows
from research.quote_or_silence import grade as first
from research.quote_or_silence.grade import (
    collapsed,
    lower,
    passed,
    resample,
    VIEWS,
    REPS,
    event,
)
from research.visual_calibration import grade as old, recount as recount_prior

from . import seal
from .seal import a as study, f, c, u, s
from research.unbound_ink import grade as previous_eval

OUT = s.OUT / "grade.json"
LEDGER = s.HOME / "decisions.gz"
SPEED = s.HOME / "clocks.gz"
SEEDS = old.SEEDS
COMPACT = {"compact": "primary", "hit": "original", "deep": "always"}
ARMS = ("every", *(k for k in u.METHODS if k != "every"), *COMPACT)
CANDIDATE = "matched"
BASELINE = "compact"


def previous(pin):
    r = c.admit(recount_prior.PUBLIC, pin)
    obj = c.admit(old.OUT, r["grade"])
    assert obj["code"] == old.scripts()
    archived = old.seal.release(obj["seal"])
    assert archived["bindings"]["fit"] == study.PROFILE
    return obj, archived


def outcomes(r, marks, p, targets):
    if err := r["failure"]:
        return {
            k: dict(failure=err, accepted=False, exact=False, spelled=False)
            for k in u.METHODS
        }
    cover = marks.covered(r["boxes"])
    exact = bool(cover) and any(
        cover == (set(range(i, j)) & marks.visible) for i, j in targets
    )
    text = collapsed(r["spelling"])
    spelled = bool(text) and text in first.listed(p, targets)
    return {
        k: dict(failure=None, accepted=r["choices"][k], exact=exact, spelled=spelled)
        for k in u.METHODS
    }


def join(meta, prior):
    roster = list(load_rows(old.LEDGER, prior["ledger"]))
    docs = {r["id"]: r for r in roster}
    assert len(docs) == len(roster)
    b = meta["release"]["bindings"]
    panel = {r["id"] for r in load_rows(f.PANEL, b["sample"])}
    rows = iter(seal.rows(meta["release"]["records"], "all"))
    refs = {}
    seen = set()
    for kind, v, p, requests, marks in first.paintings(
        b["inputs"]["old"], f.source(True)
    ):
        for q in requests:
            r = next(rows)
            key = q["id"]
            d = docs[key]
            assert r["id"] == key and d["kind"] == kind == r["kind"] and v == r["view"]
            assert d["absent"] == (not d["sites"]) and d["passage"] == r["passage"]
            assert r["failure"] or r["group"] == d["visual_group"]
            record = outcomes(r, marks, p, d["sites"])
            assert (key, v) not in seen
            seen.add((key, v))
            earlier = d["answers"][v]
            record.update({k: earlier[j] for k, j in COMPACT.items()})
            d["answers"][v] = record
            if v == "clean" and key in panel:
                refs[key] = first.listed(p, d["sites"])
                assert d["absent"] == (not refs[key])
    assert sum(len(d["answers"]) for d in roster) == len(seen) == 25078
    assert next(rows, None) is None and set(refs) == panel
    return roster, refs


def groups(rows, views):
    matrix = [
        [
            sum(r["language"] == k and r["visual_group"] == j for r in rows)
            for j in (0, 1)
        ]
        for k in ("en", "zh")
    ]
    return dict(
        n=len(rows),
        visual=matrix,
        families=len({r["group"] for r in rows}),
        pages=len({r["passage"] for r in rows}),
        views={v: {k: stats.totals(rows, v, k) for k in ARMS} for v in views},
    )


def paired(records, v, pairs, index, draws):
    nums = np.zeros((len(index), 3 + 5 * len(ARMS)))
    for r in records:
        line = nums[index[r["group"]]]
        line[int(r["absent"])] += 1
        for j, k in enumerate(ARMS):
            line[3 + 5 * j : 7 + 5 * j] += event(r["answers"][v][k], r["absent"])
    for a, b in pairs:
        line = nums[index[a["group"]]]
        assert a["group"] == b["group"]
        line[2] += 1
        for j, k in enumerate(ARMS):
            p = stats.indicators(a["answers"][v][k])
            n = stats.indicators(b["answers"][v][k])
            line[7 + 5 * j] += int(p["exact"] and n["declined"])
    combined = draws @ nums
    pos, neg, npair, *_ = combined.T
    arms = {}
    summary = {}
    for j, k in enumerate(ARMS):
        hit, spelled, declined, failed, both = combined[:, 3 + 5 * j : 8 + 5 * j].T
        refusal = stats.fraction(declined, neg)
        exact = stats.fraction(hit, pos)
        spelling = stats.fraction(spelled, pos)
        arms[k] = dict(
            location=exact,
            spelling=spelling,
            refused=refusal,
            utility=0.5 * (exact + refusal),
            balanced_spelling=0.5 * (spelling + refusal),
            both=stats.fraction(both, npair),
            retention=stats.fraction(
                hit,
                combined[:, 3 + 5 * ARMS.index("deep")]
                if k in COMPACT
                else combined[:, 3],
            ),
        )
        summary[k] = dict(
            locations=int(hit[0]),
            spellings=int(spelled[0]),
            refusals=int(declined[0]),
            failures=int(failed[0]),
            pairs=int(both[0]),
            **{t: stats.interval(x) for t, x in arms[k].items()},
        )
    delta = {
        k: {t: stats.interval(arms[CANDIDATE][t] - a) for t, a in arms[k].items()}
        for k in ARMS
        if k != CANDIDATE
    }

    against_natural = {
        t: stats.interval(arms["parallel"][t] - arms["natural"][t])
        for t in arms["parallel"]
    }
    return dict(
        translated_minus_natural=against_natural,
        positive=int(pos[0]),
        negative=int(neg[0]),
        pairs=int(npair[0]),
        methods=summary,
        minus=delta,
    )


def assess(records, cohort, reps=REPS):
    external = cohort == "transfer"
    views = ("clean",) if external else VIEWS
    rows = (
        [r for r in records if r["kind"] == "transfer"]
        if external
        else [r for r in records if r["kind"] == "dev" and r["language"] == cohort]
    )
    remain = [
        r for r in records if r["kind"] == "retention" and r["language"] == cohort
    ]
    pairs = list(stats.pairings(rows))
    index, draws = resample(rows, SEEDS[cohort], reps, stratify=external)
    detail = {v: paired(rows, v, pairs, index, draws) for v in views}
    translated = {}
    paired_loss = {}
    quality = {}
    main = groups(rows, views)
    unique = groups([r for r in rows if not any(r["overlap"].values())], views)
    retention = groups(remain, views) if not external else None
    for v in views:
        z = detail[v]
        assert z["pairs"] == len(pairs)
        for k in ARMS:
            for source, target in (
                ("utility", "balanced_site"),
                ("balanced_spelling", "balanced_spelled"),
            ):
                assert z["methods"][k][source]["value"] == main["views"][v][k][target]
        ours = z["methods"][CANDIDATE]
        floor = 0.0 if external else -0.03
        translated[v] = lower(z["translated_minus_natural"]["utility"], floor)
        paired_loss[v] = lower(z["minus"]["parallel"]["utility"], floor)
        if external:
            translated["paired"] = (
                z["methods"]["parallel"]["pairs"] > z["methods"]["natural"]["pairs"]
            )
            paired_loss["paired"] = ours["pairs"] > z["methods"]["parallel"]["pairs"]
            quality[v + "_transport"] = lower(z["minus"]["transport"]["utility"])
        quality[v + "_compact"] = lower(
            z["minus"][BASELINE]["utility"], -0.03 if cohort == "zh" else 0.0
        )
        quality[v + "_retains_hits"] = passed(ours["retention"]["value"], 0.9)
        quality[v + "_declines"] = passed(ours["refused"]["value"], 0.2)
        if retention:
            policy = retention["views"][v]
            base = policy["every"]["positive"].get("exact", 0)
            quality[v + "_retention"] = bool(
                base and policy[CANDIDATE]["positive"].get("exact", 0) * 10 >= base * 9
            )
    transfer = (
        {k: groups([r for r in rows if r["domain"] == k], views) for k in c.GROUPS}
        if external
        else None
    )
    return dict(
        summary=main,
        retention=retention,
        previously_unmatched=unique,
        domains=transfer,
        pairs=len(pairs),
        intervals=detail,
        quality=quality,
        paired_loss=paired_loss,
        translated=translated,
    )


def measure(meta, prior, refs):
    costs = []
    for r, oldr in zip(
        seal.rows(meta["release"]["records"], "timed"),
        load_rows(old.SPEED, prior["timings"]),
        strict=True,
    ):
        assert (
            r["id"] == oldr["id"]
            and r["language"] == oldr["language"]
            and r["passage"] == oldr["page"]
        )
        targets = refs[r["id"]]
        assert oldr["absent"] == (not targets)
        out = oldr.copy()
        for k in ("", "_hit", "_no", "_failed"):
            out["compact" + k] = oldr["reader" + k]
        success = not r["failure"]
        pick = success and r["choices"][CANDIDATE]
        text = collapsed(r.get("spelling"))
        out.update(
            reader=float(r["elapsed"]),
            reader_hit=bool(pick and text and text in targets),
            reader_no=bool(success and not pick),
            reader_failed=bool(not success),
        )
        costs.append(out)
    assert len(costs) == 512
    return costs


def scripts():
    return previous_eval.scripts() | c.ENGINE(
        s.HERE / "grade.py", f.HERE / "recount.py"
    )


def main(pin, before):
    t = perf_counter()
    root = c.bounds(8, False)
    if any(k.exists() for k in (OUT, LEDGER, SPEED)):
        raise FileExistsError("Results preserved")
    code = scripts()
    meta = seal.release(pin)
    prior, _ = previous(before)
    records, answers = join(meta, prior)
    costs = measure(meta, prior, answers)
    tasks = {k: assess(records, k) for k in ("en", "zh", "transfer")}
    assert tasks["en"]["pairs"] == 3644 and tasks["zh"]["pairs"] == 3
    for k, group in tasks.items():
        for view, rep in group["intervals"].items():
            for arm, ref in COMPACT.items():
                assert (
                    rep["methods"][arm]
                    == prior["tasks"][k]["intervals"][view]["methods"][ref]
                )
    prior_check = c.admit(study.ROOT / "recount.json", s.RECOUNT)
    control = c.admit(previous_eval.OUT, prior_check["grade"])
    assert control["seal"] == meta["release"]["bindings"]["historical"]
    for k, tbl in tasks.items():
        for view, r in tbl["intervals"].items():
            for name in ("every", "transport", "zero_owner"):
                assert (
                    r["methods"][name]
                    == control["tasks"][k]["intervals"][view]["methods"][name]
                )
    comparison = previous_eval.timing(costs)
    identity = (
        meta["checked"]["timing_repeated"] == 512 and prior["decision"]["transfers"]
    )
    gates = {
        k: all(all(t[k].values()) for t in tasks.values())
        for k in ("translated", "paired_loss", "quality")
    }
    gates.update(
        timing_verified=identity,
        hundredfold=identity
        and all(z["pooled"]["passes"] for z in comparison.values()),
    )
    ledger = save_rows(LEDGER, records)
    clock = save_rows(SPEED, costs)
    assert scripts() == code and meta == seal.release(pin)
    charge = c.receipt(root, t)
    assert charge["seconds"] < 3600 and not charge["swap_bytes"]
    c.write(
        OUT,
        dict(
            seal=pin,
            compact_recount=before,
            ledger=ledger,
            timings=clock,
            code=code,
            seeds=SEEDS,
            draws=REPS,
            tasks=tasks,
            speed=comparison,
            decision=gates,
            cost=charge,
        ),
    )
    print(gates, charge, f.sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
