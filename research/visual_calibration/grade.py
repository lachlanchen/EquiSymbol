"""Matched refusal, accepted-location and paired throughput estimates."""

from __future__ import annotations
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
from . import seal
from .seal import f, c, qv

OUT = f.OUT / "grade.json"
LEDGER = f.WORK / "decisions.gz"
SPEED = f.WORK / "speed.gz"
SEEDS = first.SEEDS | dict(speed_en=1200442, speed_zh=1200443)
ARMS = ("always", *(x for x in f.v.METHODS if x != "always"), "common_hit")
CANDIDATE = "primary"
BASELINE = "original"


def join(meta):
    fit = meta["bindings"]["fit"]
    saved = c.admit(first.OUT, f.REPORT)
    before = seal.old_reader()
    assert saved["seal"] == f.FREEZE and first.scripts() == saved["code"]
    book = f.source(True)
    addresses = seal.panel(meta["bindings"])
    assert addresses == f.next_batch(list(f.candidates(book)), seal.base.panel(book))[0]
    study = {x["id"] for x in addresses}
    reader = f.v.Filter.load(f.FIT, fit)
    press = f.Pictures()
    roster = list(load_rows(first.LEDGER, saved["ledger"]))
    records = {r["id"]: r for r in roster}
    raw = seal.old.rows("compact", before["packages"])
    assert len(records) == len(roster)
    refs = {}
    seen = set()
    for kind, lang, view, p, image, qs in seal.base.documents(before["bindings"], book):
        digest = seal.base.pictures.rawsha(image)
        for request in qs:
            row = next(raw)
            identity = seal.base.identity(kind, lang, view, p, digest, request)
            assert all(row[k] == a for k, a in identity.items())
            i = row["id"]
            doc = records[i]
            assert (i, view) not in seen and (
                doc["passage"],
                doc["id"],
                doc["kind"],
                doc["language"],
            ) == (identity["passage"], i, kind, lang)
            seen.add((i, view))
            group = f.v.group(reader.density, press.ids(request["question"]))
            assert doc.setdefault("visual_group", group) == group
            prior = doc["answers"][view]
            proposal = prior["always"]
            assert row["failure"] == proposal["failure"]
            if row["failure"] is None:
                action = qv.compare(group, row["scores"], reader.cuts)
                assert (
                    action["original"] == prior["separated"]["accepted"]
                    and action["confidence"] == prior["confidence"]["accepted"]
                )
            else:
                action = dict.fromkeys(ARMS, False)
            assert set(action) == set(ARMS)
            doc["answers"][view] = {k: proposal | {"accepted": action[k]} for k in ARMS}
            if i in study and view == "clean":
                refs[i] = first.listed(p, doc["sites"])
                assert bool(doc["absent"]) == (not refs[i])
    assert set(refs) == study and next(raw, None) is None
    assert sum(len(doc["answers"]) for doc in roster) == len(seen) == 25078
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
            retention=stats.fraction(hit, combined[:, 3]),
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
    effects = {}
    for metric in (
        "utility",
        "balanced_spelling",
        "both",
        "retention",
        "refused",
        "location",
    ):

        def y(k):
            return arms[k][metric]

        u = y("primary") - y("common")
        w = y("visual") - y("common_hit")
        effects[metric] = dict(
            group_if_product=stats.interval(u),
            group_if_hit=stats.interval(w),
            product_if_common=stats.interval(y("common") - y("common_hit")),
            product_if_group=stats.interval(y("primary") - y("visual")),
            interaction=stats.interval(u - w),
        )
    return dict(
        positive=int(pos[0]),
        negative=int(neg[0]),
        pairs=int(npair[0]),
        methods=summary,
        minus=delta,
        factors=effects,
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
    checks = {}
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
        checks[v + "_original"] = lower(
            z["minus"][BASELINE]["utility"], 0.0 if cohort == "en" else -0.03
        )
        checks[v + "_retains_hits"] = passed(ours["retention"]["value"], 0.9)
        checks[v + "_declines"] = passed(ours["refused"]["value"], 0.2)
        if cohort == "en":
            checks[v + "_paired"] = lower(z["minus"][BASELINE]["both"])
        if retention:
            policy = retention["views"][v]
            base = policy["always"]["positive"].get("exact", 0)
            checks[v + "_retention"] = bool(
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
        checks=checks,
        passed=all(checks.values()),
    )


def speed_records(rel, references):
    short = seal.stream(rel["records"], "reader")
    large = seal.stream(rel["records"], "general")
    result = []
    for x, y, case in zip(short, large, seal.panel(rel["bindings"]), strict=True):
        assert x["id"] == y["id"] == case["id"] and x["image"] == y["image"]
        refs = references[x["id"]]
        # Neither a failure nor a cap may count as a correct refusal.
        answer = y.get("record", {})
        stop = answer.get("stop")
        text = answer.get("text")
        proper = bool(answer.get("valid") and not y["failure"])
        decline = bool(proper and text.strip() == "?")
        release = bool(not x["failure"] and x["choices"][CANDIDATE])
        reader_hit = bool(
            release
            and collapsed(x.get("spelling")) in refs
            and collapsed(x.get("spelling"))
        )
        general_hit = bool(
            proper and not decline and collapsed(text) in refs and collapsed(text)
        )
        reader_no = bool(not x["failure"] and not release)
        result.append(
            dict(
                panel=case["panel"],
                id=case["id"],
                language=case["language"],
                domain=case["domain"],
                page=case["page"],
                absent=not refs,
                reader=float(x["elapsed"]),
                general=float(y["elapsed"]),
                capped=stop == "cap",
                complete=proper,
                reader_hit=reader_hit,
                reader_no=reader_no,
                reader_failed=bool(x["failure"]),
                general_hit=general_hit,
                general_no=decline,
                general_failed=bool(y["failure"]),
                general_wide=bool(proper and text.strip() == "？"),
            )
        )
    return result


def speed_summary(records, lang, reps=REPS):
    rows = [
        dict(r, domain=str(r["panel"]) + "/" + r["domain"])
        for r in records
        if r["language"] == lang
    ]
    loc, draws = resample(
        rows, SEEDS["speed_" + lang], reps, stratify=True, group="page"
    )
    assert len(rows) == 2 * len(loc)
    both = {}
    checks = {}
    for label, exclude in (("full", False), ("uncapped", True)):
        table = np.zeros((len(loc), 8))
        cases = [r for r in rows if not (exclude and r["capped"])]
        for r in cases:
            a = r["absent"]
            table[loc[r["page"]]] += np.asarray(
                [
                    not a,
                    a,
                    r["reader"],
                    r["general"],
                    r["reader_hit"] and not a,
                    r["reader_no"] and a,
                    r["general_hit"] and not a,
                    r["general_no"] and a,
                ]
            )
        z = draws @ table
        p, n, tr, tg, rh, rn, gh, gn = z.T
        reader = 0.5 * (stats.fraction(rh, p) + stats.fraction(rn, n))
        generator = 0.5 * (stats.fraction(gh, p) + stats.fraction(gn, n))
        gain = stats.interval(reader - generator)
        ratio = stats.interval(stats.fraction(tg, tr))
        checks[label + "_speed"] = lower(ratio, 100)
        if not exclude:
            checks["quality"] = gain["ci"] is not None and gain["ci"][0] >= -0.05
        both[label] = dict(
            questions=len(cases),
            positive=int(p[0]),
            negative=int(n[0]),
            reader=dict(
                hits=int(rh[0]),
                refusals=int(rn[0]),
                seconds=float(tr[0]),
                balanced=stats.interval(reader),
            ),
            general=dict(
                hits=int(gh[0]),
                refusals=int(gn[0]),
                seconds=float(tg[0]),
                balanced=stats.interval(generator),
            ),
            ratio=ratio,
            reader_minus_general=gain,
        )
    return dict(
        pages=len(loc),
        counts={
            k: sum(r[k] for r in rows)
            for k in (
                "complete",
                "capped",
                "reader_failed",
                "general_failed",
                "general_wide",
            )
        },
        **both,
        checks=checks,
        passes=all(checks.values()),
    )


def decide(tasks, speed, identity):
    strict = {}
    for k, t in tasks.items():
        need = {
            key: value
            for key, value in t["checks"].items()
            if not key.endswith("_original") and not key.endswith("_paired")
        }
        for view, a in t["intervals"].items():
            need[view + "_mass"] = lower(a["minus"]["confidence"]["utility"])
            if k == "en":
                need[view + "_paired"] = lower(a["minus"]["confidence"]["both"])
        strict[k] = need
    return dict(
        promote=identity and all(t["passed"] for t in tasks.values()),
        transfers=identity,
        earlier=identity and all(all(t.values()) for t in strict.values()),
        checks=strict,
        hundredfold=identity and all(z["pooled"]["passes"] for z in speed.values()),
    )


def scripts():
    return c.ENGINE(
        f.HERE / "grade.py", c.HERE / "grade.py", "research/visual_evidence/stats.py"
    )


def main(pin):
    t = perf_counter()
    root = c.bounds(8, False)
    if any(k.exists() for k in (OUT, LEDGER, SPEED)):
        raise FileExistsError("Results preserved")
    code = scripts()
    meta = seal.release(pin)
    records, answers = join(meta)
    costs = speed_records(meta, answers)
    tasks = {k: assess(records, k) for k in ("en", "zh", "transfer")}
    assert tasks["en"]["pairs"] == 3644 and tasks["zh"]["pairs"] == 3
    old = c.admit(first.OUT, f.REPORT)
    for k, group in tasks.items():
        for view, rep in group["intervals"].items():
            for a, b in (
                ("original", "separated"),
                ("always", "always"),
                ("confidence", "confidence"),
            ):
                assert (
                    rep["methods"][a]
                    == old["tasks"][k]["intervals"][view]["methods"][b]
                )
    comparison = {
        lang: {
            label: speed_summary(
                [r for r in costs if pane is None or r["panel"] == pane], lang
            )
            for label, pane in (("pooled", None), ("earlier", 0), ("additional", 1))
        }
        for lang in ("en", "zh")
    }
    gates = decide(tasks, comparison, meta["replay"]["transfers"])
    ledger = save_rows(LEDGER, records)
    timing = save_rows(SPEED, costs)
    assert scripts() == code and meta == seal.release(pin)
    charge = c.receipt(root, t)
    assert charge["seconds"] < 3600 and not charge["swap_bytes"]
    c.write(
        OUT,
        dict(
            seal=pin,
            ledger=ledger,
            timings=timing,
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
