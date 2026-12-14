"""Assess archived interval distributions. Never send a label into the reader."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from time import perf_counter
import sys

import numpy as np

from radial.stream_extent import Correction, spacing
from research import fit_stream_extent as method
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

SEED = 829310
MODELS = ("raw", "length", "nested")
FIT = "9779f1bdc602eeccc9038c36d830efffda6b9a4abc324289a0a65adf664c43a1"
SCRIPT = "research/assess_stream_extent.py"
FRESH = "20415eae00fa393e15cd84273440d4eb5ed5669714ea062f226d97cc775516fd"


def prediction(scores, answers, photo):
    n, k = scores.shape
    i, j = divmod(int(np.argmax(scores)), k)
    end = i + j + 1
    assert end <= len(photo) == n
    crop = photo.take(range(i, end)).strip_labels()
    assert len(crop) == j + 1
    v = np.asarray([scores[a, b - a - 1] for a, b in answers])
    top = float(scores[i, j])
    assert np.isfinite(v).all() and np.isfinite(top)
    total = float(np.log(np.exp(scores - top).sum()) + top)
    log_mass = float(np.logaddexp.reduce(v) - total)
    return dict(
        left=i,
        right=end,
        cells=len(crop),
        sha256=crop.fingerprint,
        exact=(i, end) in answers,
        contains=any(i <= a and b <= end for a, b in answers),
        touches=any(max(a, i) < min(b, end) for a, b in answers),
        p=float(np.exp(top - total)),
        nll=-log_mass,
        gold=float(np.exp(log_mass)),
        ties=int(np.count_nonzero(scores == top)),
    )


def grade(model, x, arm, overlap=()):
    predicted = {}
    timing = {}
    for name in MODELS:
        start = perf_counter()
        scores = x.scores.astype(np.float64) if name == "raw" else model[name].adjust(x.scores, x.blank)
        idx = int(np.argmax(scores))
        timing[name] = perf_counter() - start
        out = prediction(scores, x.positions, x.photo)
        assert idx == out["left"] * scores.shape[1] + out["cells"] - 1
        predicted[name] = out
    previous = x.arms[arm]
    assert all(predicted["raw"][k] == previous[k] for k in ("left", "right", "sha256"))
    assert abs(predicted["raw"]["p"] - previous["probability"]) <= 3e-5
    return dict(
        reader=arm,
        index=x.index,
        lang=x.lang,
        doc=x.doc,
        track=x.track,
        spacing=x.blank,
        source=x.physical,
        positions=x.positions,
        shortest=min(b - a for a, b in x.positions),
        shared=sorted(overlap),
        timing=timing,
        answers=predicted,
    )


def descriptive(rows, key):
    records = [x["answers"][key] for x in rows]

    def mean(k):
        return float(np.mean([v[k] for v in records]))

    return dict(
        exact=sum(v["exact"] for v in records),
        touch=sum(v["touches"] for v in records),
        excess=sum(v["contains"] and not v["exact"] for v in records),
        mean_cells=mean("cells"),
        median_cells=float(np.median([v["cells"] for v in records])),
        negative_log_likelihood=mean("nll"),
        gold_mass=mean("gold"),
        mode_mass=mean("p"),
        ties=sum(v["ties"] > 1 for v in records),
        milliseconds_median=float(1000 * np.median([r["timing"][key] for r in rows])),
    )


def paired(rows, first, second, seed=SEED):
    groups = defaultdict(list)
    gain = []
    loss = []
    changed = 0
    for row in rows:
        a = row["answers"][first]
        b = row["answers"][second]
        delta = int(a["exact"]) - int(b["exact"])
        groups[row["doc"]].append(delta)
        if delta == 1:
            gain.append(row["index"])
        if delta == -1:
            loss.append(row["index"])
        changed += int((a["left"], a["right"]) != (b["left"], b["right"]))
    rng = np.random.Generator(np.random.PCG64(seed))
    totals = np.array([sum(v) for v in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    sample = []
    for _ in range(40):
        draws = rng.integers(len(groups), size=(250, len(groups)))
        sample.extend(totals[draws].sum(-1) / sizes[draws].sum(-1))
    return dict(
        gains=len(gain),
        losses=len(loss),
        changed=changed,
        first_gain=next(iter(gain), None),
        first_loss=next(iter(loss), None),
        delta=(len(gain) - len(loss)) / len(rows),
        interval=np.quantile(sample, (0.025, 0.975)).tolist(),
    )


def summarize(rows):
    assert rows and len({r["index"] for r in rows}) == len(rows)
    return dict(
        n=len(rows),
        articles=len({r["doc"] for r in rows}),
        mean_spacing=float(np.mean([r["spacing"] for r in rows])),
        shared=sum(bool(r["shared"]) for r in rows),
        median_shortest=float(np.median([r["shortest"] for r in rows])),
        methods={k: descriptive(rows, k) for k in MODELS},
        comparisons={
            a + "-" + b: paired(rows, a, b)
            for a, b in (("length", "raw"), ("nested", "raw"), ("nested", "length"))
        },
    )


def pair_gate(x):
    assert set(x) == {"zh", "en"}
    tests = {}
    for lang, v in x.items():
        c = v["comparisons"]
        tests[lang + "-raw"] = c["nested-raw"]["interval"][0] > (0 if lang == "zh" else -0.03)
        tests[lang + "-length"] = c["nested-length"]["interval"][0] > -0.01
    return dict(checks=tests, passed=all(tests.values()))


def reused(models, info):
    rows = []
    seen = {s["index"]: s for s in info["rows"]}
    for x in method.archived():
        if x.track == "new":
            y = seen.pop(x.index)
            assert (y["source"], y["spacing"], y["labels"]) == (x.physical, x.blank, len(x.positions))
        rows.append(grade(models, x, "pages"))
    assert not seen and len(rows) == 1026 and len({r["doc"] for r in rows}) == 513
    tables = {}
    for key, group in (("calibration", "new"), ("separate", "repeat"), ("pooled", None)):
        tables[key] = {
            lang: summarize(
                [r for r in rows if r["lang"] == lang and (not group or r["track"] == group)]
            )
            for lang in ("en", "zh")
        }
    assert sum(r["n"] for r in tables["separate"].values()) == 682
    return rows, dict(results=tables, prospective=False)


def exclusion(extra):
    """Repeat multilingual article linkage on publisher IDs without consulting answers."""
    base = extra.prior.base
    prior = base.prior.inputs(method.PANEL)
    raw, families, *_ = base.denominators()
    articles = {}
    for dataset in raw.values():
        for d in dataset:
            title = base.norm(d["title"])
            if not title:
                continue
            group = base.signature(families.root(title))
            for p in d["paragraphs"]:
                for q in p["qas"]:
                    assert articles.setdefault(q["id"], group) == group
    banned = set()
    for entry in prior:
        if entry["track"] == "new":
            a, b = entry["ids"]
            assert articles[a] == articles[b]
            banned.update(extra.prior.fields(entry | dict(group=articles[a])))
    _, additional = extra.prior.census.screened(extra.SCREENED)
    return {
        row["rank"]: dict(
            group=articles[row["id"]],
            lang=row["language"],
            id=row["id"],
            shared=sorted(k for k, _ in set(extra.prior.fields(extra.prior.individual(row))) & banned),
        )
        for row in additional
    }


def prospective(models, signed):
    from research import grade_stream_glance as assess

    run = assess.run
    if not signed or sha(assess.RESULT) != signed or run.FRESH != FRESH:
        raise ValueError("Close the original assessment first")
    report = read(assess.RESULT)
    data, manifest = run.authenticated(report["freeze"])
    grades = [g for g in load_rows(assess.LEDGER, report["evidence"]) if g["section"] == "new"]
    extra = run.extra
    assert sha(extra.RESPONSE) == read(extra.REPORT)["references"] and sha(extra.REPORT) == FRESH
    refs = read(extra.RESPONSE)
    source = iter(extra.read_source(FRESH))
    screen = exclusion(extra)
    rows = []
    total = Counter()
    with ExitStack() as stack:
        files = {a: stack.enter_context((run.NEW / (a + ".logits")).open("rb")) for a in run.NAMES}
        j = 0
        for row in data:
            m = row["sizes"][1]
            n = m * assess.primary.W * 4
            if row["section"] != "new":
                for a in row["scores"]:
                    files[a].seek(n, 1)
                continue
            s, q, p = next(source)
            i = row["uid"]
            r = refs[i]
            assert s["index"] == i == r["index"] and s["panel"] == r["panel"] == "current"
            assert p.fingerprint == r["p_pixels"] == row["p_pixels"] and q.fingerprint == row["q_pixels"]
            assert len(p) == m and row["index"] == j == grades[j]["index"]
            assert grades[j]["doc"] == s["group"] and grades[j]["lang"] == s["language"]
            item = screen[s["rank"]]
            assert item["lang"] == s["language"] and item["group"] == s["group"]
            assert sha256(item["id"].encode()).hexdigest() == s["addresses"]
            sites = tuple(
                sorted(
                    {
                        (a, b)
                        for group in r["answers"].values()
                        for a, b in group
                        if b - a <= assess.primary.W
                    }
                )
            )
            assert sites
            blank = spacing(p)
            assert set(row["arms"]) == set(run.NAMES) == set(row["scores"])
            for name in run.NAMES:
                blob = files[name].read(n)
                assert sha256(blob).hexdigest() == row["scores"][name]
                assess.primary.verify_score(blob, m, row["arms"][name])
                trial = method.Example(
                    s["group"],
                    j,
                    s["language"],
                    "current",
                    blank,
                    np.frombuffer(blob, "<f4").reshape(m, assess.primary.W),
                    sites,
                    p.fingerprint,
                    row["arms"],
                    p,
                )
                result = grade(models, trial, name, item["shared"])
                raw = result["answers"]["raw"]
                prev = grades[j]["arms"][name]
                assert all(raw[k] == prev[k] for k in ("left", "exact", "sha256"))
                rows.append(result)
                total[name] += 1
            j += 1
            if j % 200 == 0:
                print(j, len(rows), flush=True)
        for a, f in files.items():
            assert not f.read(1) and f.tell() == (run.NEW / (a + ".logits")).stat().st_size
        assert next(source, None) is None and j == len(grades) == 903
    assert total == dict.fromkeys(run.NAMES, 903)
    tables = {}
    decisions = {}
    for name in run.NAMES:
        arms = [r for r in rows if r["reader"] == name]
        full = {lang: summarize([a for a in arms if a["lang"] == lang]) for lang in ("en", "zh")}
        assert (full["en"]["n"], full["zh"]["n"]) == (374, 529)
        tables[name] = dict(all=full)
        if any(a["shared"] for a in arms):
            tables[name]["separate"] = {
                lang: summarize([a for a in arms if a["lang"] == lang and not a["shared"]])
                for lang in ("en", "zh")
            }
        if name in ("pages", "shift"):
            decisions[name] = pair_gate(full)
    return rows, dict(
        results=tables,
        prospective=True,
        decisions=decisions,
        source=FRESH,
        prior=signed,
        release=report["freeze"],
    )


def main(target, pin, primary=None):
    if not __debug__ or target not in ("reused", "additional") or pin != FIT or sha(method.OUT) != FIT:
        raise ValueError("Check the mode and fit pin")
    start = perf_counter()
    cg = cpu()
    out = method.ROOT / (target + ".json")
    records = method.ROOT / (target + ".jsonl.gz")
    if out.exists() or records.exists():
        raise FileExistsError(out)
    fit = read(method.OUT)
    assert fit["bindings"] == method.binding()
    models = {m: Correction.load(method.OUT, FIT, m) for m in MODELS[1:]}
    rows, info = reused(models, fit) if target == "reused" else prospective(models, primary)
    ledger = save_rows(records, rows)
    report = dict(
        **info,
        script=sha(SCRIPT),
        ledger=ledger,
        fit=FIT,
        draws=10000,
        seed=SEED,
        cost=receipt(cg, start),
    )
    assert report["cost"]["swap_bytes"] == 0 and report["cost"]["seconds"] < 1800
    write(out, report)
    print(sha(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
