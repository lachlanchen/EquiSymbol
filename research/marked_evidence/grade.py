"""CoQA answers and geometric overlap with the original annotator's marked clause."""

from collections import Counter
from math import sqrt
from statistics import fmean
import sys

import numpy as np
from research.turn_memory import grade as g, census
from . import study as s, seal, project
from .study import c, previous

FILE = "scores.jsonl.gz"
GROUPS = g.GROUPS
KEYS = (
    "f1",
    "em",
    "joint_all",
    "joint",
    "cosine",
    "iou",
    "half",
    "rotated",
    "quote_cosine",
)
REASONS = (
    "joint",
    "cosine",
    "iou",
    "half",
    "rotated",
    "quote_cosine",
    "answer_exact_location",
    "supplied",
    "selected",
    "overlap",
)


def references(articles, source):
    for study, r in zip(articles, source, strict=True):
        assert study["id"] == r["id"] and study["story"] == r["story"]
        p = census.ink(r["story"])
        labels = []
        for i, (k, q, a) in enumerate(
            zip(r["questions"], study["questions"], study["answers"], strict=True)
        ):
            assert i + 1 == q["turn_id"] == a["turn_id"] == k["turn"]
            assert q["input_text"] == k["question"]
            u, v = a["span_start"], a["span_end"]
            reason = None
            if u < 0:
                reason = "absent"
            elif not (0 <= u < v <= len(p) and p[u:v] == census.ink(a["span_text"])):
                reason = "inconsistent"
            labels.append(
                dict(
                    key=(r["id"], 1 + i),
                    reason=reason,
                    lower=u,
                    upper=v,
                    polarity=census.norm(a["input_text"]) in {"yes", "no"},
                )
            )
        yield labels


def agreement(picks, lo, hi):
    assert lo >= 0 and hi > lo and sorted(set(picks)) == picks
    overlap = sum(lo <= j < hi for j in picks)
    implied = (hi - lo) * len(picks)
    cosine = overlap / sqrt(implied) if implied else 0.0
    iou = overlap / (len(picks) + hi - lo - overlap)
    return cosine, iou, overlap


def score_story(actual, guess, turns, scorer):
    assert len(actual) == len(guess) == len(turns)
    for v, (a, h, r) in enumerate(zip(actual, guess, turns, strict=True)):
        valid = r["failure"] is None and bool((r.get("text") or "").strip())
        k = (*a["key"], r.get("text") or "")
        f = scorer.compute_turn_score(*k)
        raw = dict(
            index=r["index"],
            turn=v,
            arm=h["arm"],
            mode=h["mode"],
            domain=r["domain"],
            prior=r["prior"],
            polarity=a["polarity"],
            kind=r.get("kind", "missing"),
            valid=valid,
            reason=a["reason"],
            raw_f1=float(f["f1"]),
            raw_em=float(f["em"]),
            f1=float(f["f1"]) if valid else 0.0,
            em=float(f["em"]) if valid else 0.0,
            interval=h.get("glyphs"),
            ink=r.get("original"),
            display=r.get("display"),
        )
        if a["reason"] is not None or r["mode"] == "substitute":
            yield dict(raw, joint_all=0.0, **dict.fromkeys(REASONS))
            continue
        lo, hi = a["lower"], a["upper"]
        co, iou, n = agreement(h["interval"], lo, hi)
        rotated = agreement(guess[(v + 1) % len(actual)]["interval"], lo, hi)[0]
        quote_cosine = agreement(h["quotation"], lo, hi)[0]
        joint = raw["f1"] * co
        yield dict(
            raw,
            cosine=co,
            iou=iou,
            half=iou >= 0.5,
            rotated=rotated,
            quote_cosine=quote_cosine,
            answer_exact_location=(iou >= 0.5 and raw["em"] == 1.0),
            overlap=n,
            joint_all=joint,
            joint=joint,
            supplied=hi - lo,
            selected=len(h["interval"]),
        )


def answers(panel, projection, source, scorer, labels):
    streams = iter(s.rows(projection, project.PAGES))
    for u, doc in panel.items():
        for mode in s.MEDIA:
            returns = iter(seal.rows(u, doc, mode))
            obs = []
            exact = {}
            for x, items in enumerate(labels):
                hits = []
                a = []
                for j, ref in enumerate(items):
                    answer = next(returns)
                    assert (answer["index"], answer["turn"], answer["mode"]) == (
                        x,
                        j,
                        mode,
                    )
                    assert source[x]["id"] == ref["key"][0]
                    exact[ref["key"]] = answer.get("text") or ""
                    if mode == "substitute":
                        h = dict(arm=u, mode=mode)
                    else:
                        h = next(streams)
                        assert (
                            h["index"],
                            h["turn"],
                            h["mode"],
                            h["arm"],
                            h["output"],
                        ) == (x, j, mode, u, answer.get("original"))
                    hits.append(h)
                    a.append(answer)
                obs.extend(score_story(items, hits, a, scorer))
            assert (
                next(returns, None) is None
                and len(obs) == len(exact) == len(scorer.gold_data) == 7983
            )
            em, f1 = scorer.get_raw_scores(exact)
            assert all(
                r["raw_f1"] == f1[k] and r["raw_em"] == em[k]
                for k, r in zip(exact, obs, strict=True)
            )
            yield u, mode, obs
    assert next(streams, None) is None


def report(rows):
    valid = [r for r in rows if r["cosine"] is not None]
    scores = {k: fmean(r[k] for r in valid) for k in REASONS} if valid else {}
    if not rows:
        return {"n": 0, "eligible": 0}
    return dict(
        n=len(rows),
        eligible=len(valid),
        usable=sum(r["valid"] for r in rows),
        joint_all=fmean(r["joint_all"] for r in rows),
        f1=fmean(r["f1"] for r in rows),
        em=fmean(r["em"] for r in rows),
        raw_f1=fmean(r["raw_f1"] for r in rows),
        **scores,
    )


def groups(rows):
    out = dict(
        all=report(rows),
        first=report([r for r in rows if not r["turn"]]),
        later=report([r for r in rows if r["turn"]]),
    )
    for key in ["domain", "prior", "polarity", "kind"]:
        out[key] = {
            str(v): report([r for r in rows if r[key] == v])
            for v in sorted({r[key] for r in rows})
        }
    out["length"] = {
        f"{lo}-{hi}": report([r for r in rows if lo <= (r["supplied"] or 0) <= hi])
        for lo, hi in [(1, 16), (17, 64), (65, 256), (257, 4096)]
    }
    return out


def sample(source):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    out = np.zeros((10000, len(source)), dtype=np.float64)
    for domain in GROUPS:
        ids = np.array([r["index"] for r in source if r["domain"] == domain])
        assert len(ids) == 100
        choice = rng.integers(0, 100, size=(10000, 100))
        out[:, ids] = np.bincount(
            (choice + 100 * np.arange(10000)[:, None]).ravel(), minlength=1_000_000
        ).reshape(10000, 100)
    assert np.all(out.sum(1) == 500)
    return out


def difference(a, b, draw, metric, other=None):
    rhs = other or metric
    numerator = np.zeros(500)
    denominator = np.zeros(500)
    for r, v in zip(a, b, strict=True):
        assert (r["index"], r["turn"]) == (v["index"], v["turn"])
        assert (r[metric] is None) == (v[rhs] is None)
        if r[metric] is not None:
            x = r["index"]
            denominator[x] += 1.0
            numerator[x] += float(r[metric]) - float(v[rhs])
    draws = draw @ numerator / (draw @ denominator)
    assert np.isfinite(draws).all()
    return dict(
        n=int(denominator.sum()),
        change=float(numerator.sum() / denominator.sum()),
        ci=np.quantile(draws, [0.025, 0.975], method="linear").tolist(),
    )


def contrasts(ledger, source):
    draws = sample(source)
    result = {}
    for mode in ("clean", "typed"):
        pairs = {}
        for u, v in [("root", "words"), ("flat", "words"), ("root", "flat")]:
            a, b = ledger[u][mode], ledger[v][mode]
            pairs[u + "-" + v] = {k: difference(a, b, draws, k) for k in KEYS}
        for u in s.READERS:
            a = ledger[u][mode]
            pairs[u + "-rotated"] = {
                "cosine": difference(a, a, draws, "cosine", "rotated")
            }
            pairs[u + "-quotation"] = {
                "cosine": difference(a, a, draws, "cosine", "quote_cosine")
            }
            if mode == "clean":
                b = ledger[u]["substitute"]
                pairs[u + "-substitute"] = {"f1": difference(a, b, draws, "f1")}
        result[mode] = pairs
    return result


def decide(results, cmp):
    outcomes = {}

    def lower(k, metric):
        return cmp["clean"][k][metric]["ci"][0]

    choice = None
    for u in s.TREATMENTS:
        full = results[u]["clean"]["all"]
        conditions = dict(
            joint=lower(u + "-words", "joint") > 0,
            evidence=lower(u + "-words", "cosine") > 0,
            replies=20 * full["usable"] >= 19 * full["n"],
            f1=full["f1"] > 0.40,
            retains=lower(u + "-words", "f1") > -0.02,
            responds=lower(u + "-substitute", "f1") > 0,
            attends=lower(u + "-rotated", "cosine") > 0,
        )
        outcomes[u] = dict(
            conditions=conditions,
            gain=conditions["joint"] and conditions["evidence"],
            qualifies=all(conditions.values()),
        )
        if all(conditions.values()):
            choice = u
    return dict(
        by_arm=outcomes, specific=lower("root-flat", "joint") > 0, preferred=choice
    )


def open_all(pin):
    info = s.read("project", pin)
    assert info["verified"]
    s.file(info, project.PAGES)
    return info, project.stored(info["seal"])


def main(pin, prior):
    t, b = s.begin(
        "result",
        s.path("project"),
        s.path("seal"),
        previous.path("result"),
        previous.R / "grade.py",
        s.R / "grade.py",
        s.R / "project.py",
        s.R / "seal.py",
        c.check(census.SCORER, census.PIN),
    )
    info, (sealed, jobs) = open_all(pin)
    old = previous.read("result", prior)
    assert old["seal"] == sealed["baseline"]
    source, scorer = g.references(verify_original(sealed["baseline"]))
    raw = c.read(census.DEV, census.d.DEV)["data"]
    labels = list(references(raw, source))
    reasons = Counter(k["reason"] or "valid" for row in labels for k in row)
    data = {u: {} for u in s.READERS}
    for u, mode, rows in answers(jobs, info, source, scorer, labels):
        data[u][mode] = rows
        print(u, mode, report(rows), flush=True)
    results = {u: {k: groups(z) for k, z in tests.items()} for u, tests in data.items()}
    for mode in s.MEDIA:
        now = results["words"][mode]["all"]
        ref = old["reports"][g.title("words", mode)]["all"]
        assert all(abs(now[k] - ref[k]) < 1e-11 for k in ("f1", "em", "usable", "n"))
    rows = (r for arm in data.values() for mode in arm.values() for r in mode)
    files = {FILE: c.rows(s.W / FILE, rows)}
    comparison = contrasts(data, source)
    outcome = decide(results, comparison)
    print(outcome, flush=True)
    s.finish(
        "result",
        t,
        b,
        project=pin,
        prior=prior,
        seal=info["seal"],
        files=files,
        registration=s.PLAN,
        reasons=dict(reasons),
        decision=outcome,
        results=results,
        comparisons=comparison,
        seed=s.SEED,
        panels=9,
        rows=9 * 7983,
        draws=10000,
    )


def verify_original(pin):
    receipt = previous.read("seal", pin)
    return seal.verify.open_runs(receipt["runs"])


if __name__ == "__main__":
    main(*sys.argv[1:])
