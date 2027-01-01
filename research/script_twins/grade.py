"""Article-paired analysis of camera errors and complete answers."""

from collections import Counter
import math
import sys

import numpy as np

from research.open_reading import grade as g, check as audit, reserve as ro
from . import study as s, emit, inspect_ink
from .study import c, old

DETAIL = "grades.jsonl.gz"


def conditions(era):
    return emit.FRESH if era == "tc" else ("original", *emit.NEW)


def score(v, refs, lang):
    answer = v.get("answer", "")
    ok = g.judge(answer, refs, lang)
    independent, f1 = audit.score(answer, refs, lang)
    assert ok["exact"] == independent and abs(ok["f1"] - f1) < 1e-12
    return dict(
        **ok,
        unavailable=int(v["status"] != "chosen"),
        packet=v.get("packet"),
        ms=v["ms"],
        answer_ms=v.get("answer_ms"),
        count=v["count"],
        literal=v["literal"],
    )


def distance(v, text):
    out = g.distance(v, text)
    out["intact"] = int(out["edits"] == 0)
    return out


def events(plan, answers, forms):
    added = set(forms.new.values())

    def have(t):
        return sum(x in added for x in t)

    for key, (panel, rows, store) in plan.items():
        for p, ref in zip(rows, store.rows(panel, ro.REFERENCES), strict=True):
            assert all(p[z] == ref[z] for z in ("lang", "pid", "group", "donor"))
            lang = p["lang"]
            era = lang if key == "retained" else "tc"
            modes = conditions(era)
            for i, (q, tgt) in enumerate(zip(p["items"], ref["values"], strict=True)):
                assert tgt["id"] == q["id"] and tgt["locs"]
                row = {m: answers[era, p["pid"], i, m] for m in modes}
                vals = {}
                errors = {}
                for m in modes:
                    z = row[m]
                    assert z["query"] == q["id"]
                    vals[m] = score(z, tgt["gold"], lang)
                    # Visible glyphs score in their original form, even for alias inputs.
                    errors[m] = dict(
                        page=distance(z["p"], p["passage"]),
                        question=distance(z["q"], q["text"]),
                    )
                    if i:
                        assert z["p"] == answers[era, p["pid"], 0, m]["p"]
                for a, b in (
                    ("original", "alias"),
                    ("optics", "joint"),
                    ("typed", "typed_alias"),
                ):
                    if a in row and b in row:
                        assert all(row[a][f] == row[b][f] for f in ("p", "q"))
                vals[emit.COMPANION] = score(
                    answers[era, p["pid"], 1 - i, "joint"], tgt["gold"], lang
                )
                wanted = tgt["gold"]
                yield dict(
                    era=era,
                    group=p["group"],
                    pid=p["pid"],
                    side=i,
                    query=q["id"],
                    added_page=have(p["passage"]),
                    added_question=have(q["text"]),
                    added_answer=any(have(t) for t in wanted),
                    arms=vals,
                    errors=errors,
                )


def interval(counts, draws, num, den):
    values = (draws @ num) / (draws @ den)
    assert np.isfinite(values).all() and counts == len(num) == len(den)
    return dict(
        mean=float(num.sum() / den.sum()),
        ci=np.quantile(values, [0.025, 0.975]).tolist(),
    )


def report(era, rows):
    modes = conditions(era)
    controls = (*modes, emit.COMPANION)
    groups = sorted({r["group"] for r in rows})
    assert all(r["era"] == era for r in rows)
    assert all(
        a["side"] == 0 and b["side"] == 1 and a["pid"] == b["pid"]
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    )
    n = len(groups)
    index = {k: i for i, k in enumerate(groups)}
    ix = np.array([index[r["group"]] for r in rows])

    def grouped(v, page=False):
        return np.bincount(ix[::2] if page else ix, weights=v, minlength=n)

    rng = np.random.Generator(np.random.PCG64(s.SEED))
    a = rng.integers(n, size=(10000, n))
    draws = np.stack([np.bincount(w, minlength=n) for w in a])
    count = grouped(np.ones(len(rows)))
    exact = {}
    results = {}
    errors = {}
    for mode in controls:
        v = [r["arms"][mode] for r in rows]
        hit = np.array([a["exact"] for a in v])
        exact[mode] = hit
        times = [x["answer_ms"] for x in v if x["answer_ms"] is not None]
        results[mode] = dict(
            exact=int(hit.sum()),
            rate=interval(n, draws, grouped(hit), count),
            f1=math.fsum(x["f1"] for x in v) / len(v),
            both=int(hit.reshape(-1, 2).prod(1).sum()),
            unavailable=sum(x["unavailable"] for x in v),
            cells=sum(x["count"] for x in v),
            literals=sum(x["literal"] for x in v),
            median_warm_ms=float(np.median(times)) if times else None,
            changes_group_exact=sum(
                int(x["exact"])
                for x, r in zip(v, rows, strict=True)
                if r["added_answer"]
            ),
        )
        if mode == emit.COMPANION:
            continue
        errors[mode] = {}
        for field in ("page", "question"):
            page = field == "page"
            z = [r["errors"][mode][field] for r in (rows[::2] if page else rows)]
            totals = Counter()
            for x in z:
                totals.update(x)
            errors[mode][field] = dict(
                **totals,
                units=len(z),
                cer=totals["edits"] / totals["chars"],
                no_spaces=totals["compact_edits"] / totals["compact_chars"],
            )
    contrast = {}
    pairs = [("joint", m) for m in controls if m != "joint"] + [("optics", "original")]
    if era == "tc":
        pairs.extend([("typed_alias", "typed"), ("alias", "original")])
    for x, y in pairs:
        delta = exact[x] - exact[y]
        contrast[x + "_minus_" + y] = dict(
            **interval(n, draws, grouped(delta), count),
            gained=int((delta > 0).sum()),
            lost=int((delta < 0).sum()),
        )
    shifts = {}
    for name in ("page", "question"):
        only = name == "page"
        part = rows[::2] if only else rows
        shifts[name] = {}
        for prefix in ("", "compact_"):

            def sub(k, metric):
                return np.array([r["errors"][k][name][prefix + metric] for r in part])

            a, b = sub("original", "edits"), sub("joint", "edits")
            d = sub("original", "chars")
            assert np.array_equal(d, sub("joint", "chars"))
            shifts[name][prefix + "cer"] = dict(
                **interval(n, draws, grouped(a - b, only), grouped(d, only)),
                fewer=int((a > b).sum()),
                more=int((a < b).sum()),
            )
    return dict(
        articles=n,
        pages=len(rows) // 2,
        questions=len(rows),
        answers_with_new_form=sum(int(r["added_answer"]) for r in rows),
        questions_with_new_form=sum(int(bool(r["added_question"])) for r in rows),
        page_form_events=sum(int(r["added_page"]) for r in rows[::2]),
        arms=results,
        errors=errors,
        exact_paired=contrast,
        cer_before_minus_after=shifts,
    )


def decision(results):
    primary = results["tc"]
    limits = primary["exact_paired"]
    checks = dict(
        coverage=primary["articles"] >= 64,
        camera=primary["cer_before_minus_after"]["page"]["cer"]["ci"][0] > 0,
        answer=10 * primary["arms"]["joint"]["exact"] >= 3 * primary["questions"],
        gain=limits["joint_minus_original"]["ci"][0] > 0,
        question=limits["joint_minus_exchange"]["ci"][0] > 0,
    )
    stability = {
        k: results[k]["exact_paired"]["joint_minus_original"]["ci"][0] > -0.03
        for k in ("en", "zh")
    }
    return dict(
        checks=checks,
        retention=stability,
        optional=all(checks.values()),
        eligible_for_browser_default_check=all(checks.values())
        and all(stability.values()),
    )


def main(pin):
    t, b = s.begin(
        "score",
        s.R / "grade.py",
        old.R / "check.py",
        old.R / "corpus.py",
        *inspect_ink.CODE,
        c.check(s.path("outputs"), pin),
    )
    log = s.read("outputs", pin)
    plan = emit.arrangements(log["reservation"])
    answers, verified, forms = inspect_ink.inspect(log, plan)
    print("inspected", dict(verified), flush=True)
    rows = list(events(plan, answers, forms))
    results = {
        lang: report(lang, [r for r in rows if r["era"] == lang]) for lang in emit.LANGS
    }
    first = old.read("score", s.CONTROL)
    for lang, record in results.items():
        if lang != "tc":
            y = first["estimates"][lang]["arms"]["print"]
            v = record["arms"]["original"]
            assert (
                y["exact"] == v["exact"]
                and y["both"] == v["both"]
                and abs(y["f1"] - v["f1"]) < 1e-13
            )
        print(lang, {k: v["exact"] for k, v in record["arms"].items()}, flush=True)
    assert verified["reopened"] == log["counts"]["chosen"]
    gates = decision(results)
    print(gates, flush=True)
    s.finish(
        "score",
        t,
        b,
        outputs=pin,
        seed=s.SEED,
        reservation=log["reservation"],
        estimates=results,
        verified_marks=verified,
        decision=gates,
        files={DETAIL: c.rows(s.W / DETAIL, rows)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
