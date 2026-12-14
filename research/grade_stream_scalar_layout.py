"""Article-paired test of spacing decisions and physical error with the same scalar digits."""

from math import fsum
from time import perf_counter
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein
from radial.stream_scalar import letters
from radial.stream_selection_base import lexicon
from research import emit_stream_scalar_layout as release, check_stream_scalar_layout as verify
from research import grade_stream_scalar_cuts as prev
from research import audit_stream_reading_transfer as replay, audit_stream_entrance as second
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

HERE = "research/grade_stream_scalar_layout.py"
OUT = release.PUBLIC / "result.json"
LEDGER = release.LOCAL / "judgments.jsonl.gz"


def paired(a, b, error):
    d = np.asarray(a, dtype=float) - b
    x = prev.former.interval(d)
    y = second.compare(d)
    for u, v in zip(x["ci"], y["ci"], strict=True):
        replay.compare(u, v, error)
    replay.compare(x, y | {"ci": x["ci"]}, error)
    return x


def score(cases, outputs, articles, error):
    refs = prev.former.old.reference(articles)
    grades = list(prev.former.old.scores(cases, articles, outputs, refs))
    indexed = {(x["id"], x["number"], x["arm"]): x for x in grades}
    assert len(indexed) == len(cases) == 3440
    for k, head, details in second.verify_records(
        articles, [cases], [outputs], indexed, replay.keyset(articles)
    ):
        replay.compare(head | details, indexed.pop(k), error)
    assert not indexed
    return grades


def controls():
    assert (
        sha(prev.crop.OUT) == prev.CROPS
        and sha(prev.crop.out.m.PUBLIC / "verification.json") == prev.CHECKED
    )
    assert sha(prev.OUT) == release.GRADE
    path = "answers.jsonl.gz"
    archive = read(prev.OUT)
    adaptation = read(prev.crop.OUT)
    baseline = [
        r
        for r in load_rows(prev.STORE, archive["grades"])
        if r["arm"] in ("scalar-clean", "scalar-noisy")
    ]
    cuts = [
        r
        for r in load_rows(prev.crop.ROOT / path, adaptation["files"][path])
        if r["arm"].endswith("-cuts")
    ]
    assert len(baseline) == len(cuts) == 688
    return archive, adaptation, baseline, cuts


def analyze(articles, pages, items, cases, grades, codec, error):
    prior, adapted, base, cuts = controls()
    ids = {(r["id"], r["arm"], r["number"]): r["ids"] for r in cases}
    observed = {x["address"]: letters(x["digits"]) for x in items}
    page = {(r["id"], r["edition"]): r for r in pages}
    result = {}
    checks = {}
    for lang in ("en", "zh"):
        originals = {u["id"]: u for u in articles if u["task"] == "read" and u["lang"] == lang}
        cases_order = sorted(originals)
        n = len(cases_order)
        assert n == (96 if lang == "en" else 76)
        assert len({u["unit"] for u in originals.values()}) == n
        for side in release.EDITION:
            key = side + "_" + lang
            edits = {}
            rates = {}
            samples = {}
            stats = {}
            raw_view = {}
            physical = {}
            for arm in (*release.ARMS, "raw", "cuts"):
                if arm == "cuts":
                    entries = cuts
                    mark = side + "-cuts"
                elif arm == "raw":
                    entries = base
                    mark = "scalar-" + side
                else:
                    entries = grades
                    mark = side + "-" + arm
                block = {
                    (v["id"], v["number"]): v for v in entries if v["arm"] == mark and v["lang"] == lang
                }
                assert len(block) == n * 2
                raw_view[arm] = block
                chosen = [block[k, j] for k in cases_order for j in range(2)]
                assert all(v["unit"] == originals[v["id"]]["unit"] for v in chosen)
                hits = np.asarray([v["exact"] for v in chosen], int).reshape(n, 2)
                samples[arm] = {"exact": hits.mean(1), "both": hits.min(1)}
                stats[arm] = dict(
                    questions=n * 2,
                    exact=int(hits.sum()),
                    both=int(hits.min(1).sum()),
                    eos=sum(v["eos"] for v in chosen),
                    clipped=sum(v["truncated"] for v in chosen),
                    f1=fsum(v["f1"] for v in chosen) / (n * 2),
                )
                if arm == "cuts":
                    continue
                metrics = []
                for k in cases_order:
                    rec = page[k, side]
                    ref = originals[k]["source"]
                    text = observed[rec["file"]] if arm == "raw" else rec["proposed"][arm]
                    origin = codec.encode(ref)
                    a = Levenshtein.distance(ref, text)
                    b = Levenshtein.distance(origin, codec.encode(text))
                    assert replay.edit(ref, text) == a
                    metrics.append([len(ref), a, len(origin), b, int(a == 0)])
                measure = np.asarray(metrics)
                total, d, words, delta, ok = map(int, measure.sum(axis=0))
                physical[arm] = dict(cells=total, errors=d, tokens=words, token_errors=delta, whole=ok)
                rates[arm] = measure[:, 1] / measure[:, 0]
                edits[arm] = measure[:, 1]
            parent = prior["performance"]["read/" + lang]["arms"]["scalar-" + side]
            reference = adapted["questions"][key]["scores"]["cuts"]
            for m in ("exact", "both", "eos"):
                assert parent[m] == stats["raw"][m] and reference[m] == stats["cuts"][m]
            assert physical["raw"]["errors"] == prior["physical"]["read/" + lang + "/" + side]["cells"]
            comparisons = {}
            for name, features in samples.items():
                if name == "own":
                    continue
                summary = {m: paired(samples["own"][m], features[m], error) for m in ("exact", "both")}
                if name != "cuts":
                    summary.update(
                        saved=paired(edits[name], edits["own"], error),
                        saved_fraction=paired(rates[name], rates["own"], error),
                    )
                comparisons[name] = summary
            pair = [(k, j) for k in cases_order for j in (0, 1)]
            different = sum(
                ids[k, side + "-camera", j] != ids[k, side + "-unbroken", j] for k, j in pair
            )
            responses = sum(
                (raw_view["camera"][x]["wire"], raw_view["camera"][x]["stop"])
                != (raw_view["unbroken"][x]["wire"], raw_view["unbroken"][x]["stop"])
                for x in pair
            )
            checks[key + "_edit"] = (
                comparisons["raw"]["saved"]["ci"][0] > 0
                and comparisons["raw"]["saved_fraction"]["ci"][0] > 0
            )
            checks[key + "_language"] = stats["own"]["both"] + 3 >= stats["cuts"]["both"]
            result[key] = dict(
                articles=n,
                raw_errors=physical,
                scores=stats,
                vs=comparisons,
                seam_inputs=different,
                seam_answers=responses,
            )
    return result, checks


def main(frozen, checked):
    t = perf_counter()
    root = cpu()
    if not __debug__ or OUT.exists() or sha(verify.OUT) != checked:
        raise ValueError("First analysis of a verified release only")
    physical = read(verify.OUT)
    assert physical["native"] == frozen and physical["script"] == sha(verify.HERE)
    _, pages, cases, outputs = release.verify(frozen)
    _, articles, _, _, items = release.scalar.verify(release.OLD)
    codec, _ = lexicon()
    error = []
    evaluations = score(cases, outputs, articles, error)
    table, tests = analyze(articles, pages, items, cases, evaluations, codec, error)
    # An interrupted receipt can leave the atomically written score file in place.
    # Require an exact item-by-item replay before reusing it.
    recovery = LEDGER.exists()
    if recovery:
        ledger = sha(LEDGER)
        assert list(load_rows(LEDGER, ledger)) == evaluations
    else:
        ledger = save_rows(LEDGER, evaluations)
    write(
        OUT,
        dict(
            protocol=release.DESIGN,
            native=frozen,
            verified=checked,
            cuts=prev.CROPS,
            raw=release.GRADE,
            bindings={
                s: sha(s)
                for s in (HERE, prev.HERE, second.HERE, "research/audit_stream_reading_transfer.py")
            },
            rows=ledger,
            previous_ledger_matched=recovery,
            n=len(evaluations),
            results=table,
            tests=tests,
            optional=all(tests.values()),
            default_change=False,
            draws=10000,
            seed=prev.former.SEED,
            discrepancy=max(error),
            cost=receipt(root, t),
        ),
    )
    print(sha(OUT), tests, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
