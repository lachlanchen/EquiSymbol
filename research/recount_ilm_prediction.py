"""Recompute the reading comparisons from emitted addresses with a direct article resampler.

Use the original locked reference accessor. The prior verifier authenticates every
picture, full score grid and wire. No model or grading procedure is run here.
"""

from collections import Counter, defaultdict
from time import perf_counter
import sys
import numpy as np

from research import emit_ilm_prediction as raw, grade_stream_parallel as prior
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

SEEDS = (604107, 604108, 604109)
METHODS = ("effect", "detached", "displaced", "same", "whole")
IDS = tuple(f"{m}-{s}" for m in METHODS for s in SEEDS)
ROOT = raw.fit.PUB
TRACK = raw.fit.PRIVATE
PUBLIC = ROOT / "recount.json"


def load(pin):
    if not __debug__ or not pin or sha(ROOT / "result.json") != pin:
        raise ValueError("External outcome digest required")
    audit = read(ROOT / "result.json")
    assert sha(raw.FINAL) == audit["predictions"] and sha(ROOT / "verified.json") == audit["verified"]
    assert (audit["draws"], audit["seed"], audit["seeds"]) == (10000, 604211, list(SEEDS))
    assert sha(raw.prior.FREEZE) == raw.SOURCE and sha(prior.RESULT) == audit["old"]
    for name, file in audit["code"].items():
        assert sha(name) == file
    truth = prior.labels(read(raw.prior.FREEZE))
    emitted = load_rows(raw.DEST / "rows.gz", read(raw.FINAL)["files"]["rows.gz"])
    saved = load_rows(TRACK / "outcomes.gz", audit["ledger"])
    control = load_rows(prior.GRADES, read(prior.RESULT)["ledger"])
    groups = defaultdict(list)
    counted = Counter()
    seen = set()
    replicas = Counter()
    for o, r, c in zip(emitted, saved, control, strict=True):
        key, section, view = o["uid"], o["section"], o["view"]
        assert (key, section, view) not in seen
        seen.add((key, section, view))
        assert all(
            o[k] == c[k] == r[k] for k in ("uid", "sizes", "section", "view", "p_pixels", "q_pixels")
        )
        assert set(o["arms"]) == set(r["arms"]) == set(IDS)
        tags = [section]
        if section == "development":
            exposure, allowed, _ = truth[2][key]
            lang, doc = "zh", exposure["article"]
            tags.extend(n for n in ("screened", "article_screened") if exposure[n])
        elif section == "mixed":
            lang, doc, _, allowed, _ = truth[0][key]
        else:
            data, allowed = truth[1][key]
            lang, doc = data["language"], data["group"]
            if section == "extra":
                tags.append(data["panel"])
        assert (r["language"], r["article"]) == (lang, doc)
        row = []
        for name in IDS:
            pred = o["arms"][name]
            left, right = pred["left"], pred["right"]
            assert 0 <= left < right <= o["sizes"][1] and 1 <= right - left <= 96
            exact = any(left == begin and right == end for begin, end in allowed)
            item = r["arms"][name]
            assert (exact, left, right, pred["sha256"], pred["probability"]) == (
                item["exact"],
                item["left"],
                item["right"],
                item["pixels"],
                item["score"],
            )
            if name == "detached-604107":
                replicas.update(n=1)
                for k in ("left", "right", "exact", "pixels"):
                    replicas[k] += int(item[k] == c["arms"]["together"][k])
            row.append((exact, left, right))
        counted.update(questions=1, responses=len(row))
        record = (key, doc, np.asarray(row, dtype=np.int64).reshape(len(METHODS), len(SEEDS), 3))
        for tag in tags:
            groups[f"{tag}/{view}/{lang}"].append(record)
    assert replicas == audit["replay"] and counted == {"questions": 6752, "responses": 101280}
    assert sorted(groups) == sorted(audit["single"])
    return groups, audit, counted


def panels(rows, counterpart=None):
    people = [doc for _, doc, _ in rows]
    b = np.stack([vals for _, _, vals in rows])
    if counterpart is not None:
        fetch = {q: (doc, answer) for q, doc, answer in counterpart}
        assert len(fetch) == len(counterpart) == len(rows) and all(
            fetch[q][0] == doc for q, doc, _ in rows
        )
        c = np.stack([fetch[q][1] for q, _, _ in rows])
    totals = {}
    statistics = [("effect", k) for k in METHODS[1:]]
    for k, m in enumerate(METHODS):
        ok = b[:, k, :, 0]
        if counterpart is None:
            totals[m] = ok
        else:
            after = c[:, k, :, 0]
            identical = (b[:, k, :, 1:] == c[:, k, :, 1:]).all(axis=2)
            totals[m] = ok * after
            totals[m + ".intact"] = ok
            totals[m + ".changed"] = after
            totals[m + ".unchanged"] = identical.astype(np.int64)
            totals[m + ".stable_error"] = identical * (1 - ok) * (1 - after)
            totals[m + ".recovered"] = (1 - ok) * after
            totals[m + ".lost"] = ok * (1 - after)
            statistics.append((m + ".intact", m + ".changed"))
    return people, totals, statistics


def verify(people, stats, contrasts, report, *, draws=10000, seed=604211):
    """Draw a list of articles and look up its question denominators and numerators directly."""
    n = len(people)
    bydoc = defaultdict(list)
    for j, doc in enumerate(people):
        bydoc[doc].append(j)
    assert (n, len(bydoc)) == (report["n"], report["articles"])
    assert {k: z.sum(0).tolist() for k, z in stats.items()} == report["by_seed"]
    columns = {a + "-" + b: stats[a] - stats[b] for a, b in contrasts}
    assert columns.keys() == report["tests"].keys()
    byq = np.stack([z.sum(-1) for z in columns.values()], axis=1)
    grouped = np.stack([byq[g].sum(0) for g in bydoc.values()])
    weights = np.array([len(g) * len(SEEDS) for g in bydoc.values()])
    rng = np.random.default_rng(seed)
    vals = []
    for i in range(0, draws, 109):
        idx = rng.integers(len(bydoc), size=(min(109, draws - i), len(bydoc)))
        vals.append(grouped[idx].sum(1) / weights[idx].sum(1, keepdims=True))
    sorted_draws = np.sort(np.concatenate(vals), axis=0)

    def q(p):
        index = p * (draws - 1)
        i = int(index)
        return sorted_draws[i] * (1 - (index - i)) + sorted_draws[int(np.ceil(index))] * (index - i)

    bounds = np.stack([q(0.025), q(0.975)], axis=1)
    tolerance = 0.0
    for i, (key, delta) in enumerate(columns.items()):
        v = report["tests"][key]
        assert (
            v["gains"] == (delta == 1).sum(0).tolist() and v["losses"] == (delta == -1).sum(0).tolist()
        )
        assert v["net_gains"] == (byq[:, i] > 0).sum() and v["net_losses"] == (byq[:, i] < 0).sum()
        assert (
            v["mean"] == delta.sum() / (n * len(SEEDS)) and v["by_seed"] == (delta.sum(0) / n).tolist()
        )
        tolerance = max(tolerance, float(np.max(np.abs(bounds[i] - v["ci"]))))
    if not tolerance < 1e-14:
        raise ValueError("Paired intervals disagree")
    return tolerance, len(contrasts)


def switches(basic, joint):
    def low(key, arm="effect-detached", paired=False):
        return (joint if paired else basic)[key]["tests"][arm]["ci"][0]

    entire = "development/alternate/zh"
    main = dict(
        development=low("development/original/zh") > 0,
        mlqa=low("extra/same/zh") > 0,
        two_prints=low(entire, paired=True) > 0,
        english=low("extra/same/en") > -0.03,
        mixed_english=low("mixed/mixed/en") > -0.03,
    )
    for lang in ("zh", "en"):
        main["erase_" + lang] = low("extra/erased/" + lang, "effect.intact-effect.changed", True) > 0
    claim = {k: low("extra/same/zh", "effect-" + k) > 0 for k in ("whole", "displaced")}
    transfer = {v: low(v, "effect-same", True) > 0 for v in (entire, "altered/forms/zh")}
    ok = all(main.values())
    return dict(
        main=main,
        effect=claim,
        cross_print=transfer,
        qualifies=ok,
        attribution=ok and all(claim.values()),
        transfer=ok and all(transfer.values()),
    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    groups, result, counts = load(pin)
    drift = 0.0
    panels_n = 0
    sensitivity = {}
    for split in ("single", "paired"):
        for key, record in result[split].items():
            counterpart = None
            subject = groups[key]
            if split == "paired":
                region, _, language = key.split("/")
                parent = {"extra": "extra/same", "mixed": "mixed/mixed", "altered": "reserve/same"}.get(
                    region, region + "/original"
                )
                counterpart = subject
                subject = groups[parent + "/" + language]
            reps = panels(subject, counterpart)
            error, tests = verify(*reps, record)
            if split == "single":
                # Distribution of solved questions across initial mask/dropout seeds.
                sensitivity[key] = {
                    m: np.bincount(reps[1][m].sum(1), minlength=4).tolist() for m in METHODS
                }
            drift = max(drift, error)
            counts.update(intervals=tests)
            panels_n += 1
    assert result["decision"] == switches(result["single"], result["paired"])
    cost = receipt(cg, start)
    assert cost["seconds"] < 5400 and cost["swap_bytes"] == 0
    write(
        PUBLIC,
        dict(
            source=sha(__file__),
            result=pin,
            counts=dict(counts),
            panels=panels_n,
            interval_drift=drift,
            matched_control=result["replay"],
            decision=result["decision"],
            seeds_correct_histogram=sensitivity,
            cost=cost,
        ),
    )
    print(sha(PUBLIC), counts, drift, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
