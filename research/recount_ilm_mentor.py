"""Recompute the reading comparisons from emitted addresses with a direct article resampler.

Use the original locked reference accessor. The prior verifier authenticates every
picture, full score grid and wire. No model or grading procedure is run here.
"""

from collections import Counter, defaultdict
from time import perf_counter
import sys
import numpy as np

from research import emit_ilm_mentor as raw, grade_stream_parallel as prior
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.recount_ilm_prediction import verify
from research.emit_stream_inline import cpu, receipt

SEEDS = (604107, 604108, 604109)
METHODS = ("hidden", "detached", "moved", "visible")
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
    assert replicas == audit["replay"] and counted == {"questions": 6752, "responses": 81024}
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
    statistics = [("hidden", k) for k in METHODS[1:]]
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


def switches(a, b, pairs):
    zh = ["extra/same/zh", "mixed/mixed/zh"]

    def lower(panel, group, term):
        return panel[group]["tests"][term]["ci"][0]

    questions = {
        k: lower(b, k + "/erased/zh", "hidden.intact-hidden.changed") > 0 for k in ("mixed", "extra")
    }
    wins = {
        other + "-" + s: lower(a, s, "hidden-" + other) > 0
        for s in zh
        for other in ["moved", "detached"]
    }
    floors = {
        s: lower(a, s, "hidden-detached") > -0.03
        for s in ["development/original/zh", "extra/same/en", "mixed/mixed/en"]
    }
    floors["both"] = lower(pairs, "zh", "hidden-detached") > -0.01
    test = {s: lower(a, s, "hidden-visible") > 0 for s in zh}
    ok = all(wins.values()) and all(floors.values()) and all(questions.values())
    return dict(
        erasure=questions,
        chinese=wins,
        retained=floors,
        visibility=test,
        passed=ok,
        hiding=ok and all(test.values()),
    )


def double(rows):
    # Independent page pairing via the old six-position panel key.
    catalog = {}
    for uid, title, y in rows:
        assert uid % 6 in (2, 3)
        catalog.setdefault(uid // 6, []).append((title, y))
    docs = []
    values = []
    for (a, i), (b, j) in catalog.values():
        assert a == b
        docs.append(a)
        values.append((i, j))
    u, v = np.stack(values, axis=1)
    out = {}
    for k, name in enumerate(METHODS):
        out[name] = u[:, k, :, 0] * v[:, k, :, 0]
        out[name + ".neither"] = (u[:, k, :, 0] + v[:, k, :, 0]) == 0
        out[name + ".same"] = np.all(u[:, k, :, 1:] == v[:, k, :, 1:], axis=-1)
    return docs, out, [("hidden", v) for v in METHODS[1:]]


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
    for lang, panel in result["both"].items():
        delta, n = verify(*double(groups["mixed/mixed/" + lang]), panel)
        drift = max(drift, delta)
        counts.update(intervals=n)
        panels_n += 1
    assert result["decision"] == switches(result["single"], result["paired"], result["both"])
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
