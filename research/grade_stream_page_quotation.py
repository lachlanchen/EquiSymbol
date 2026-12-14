"""Read the sealed score files and compare original physical answers, paired by article."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np

from research import emit_stream_page_quotation as trial
from research import grade_stream_attention_transfer as earlier
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

old = earlier.old
W = trial.INTERVAL
SCRIPT = "research/grade_stream_page_quotation.py"
ROOT = trial.fit.PUBLIC
OUT = ROOT / "result.json"
LEDGER = ROOT / "questions.jsonl.gz"
PRIOR = "50714376e0a05b0b10bf647abd40f58ef0e66db26badead9f9b8996638289ae8"
CHECK = "332dce6e3099658e55eeed2fc2cd613cc2707a374885f66bdce56ef9f9979ebe"
SEED = 8122722
DRAWS = 10000
PAST = ("student-alone", "student-partner", "image", "native", "partner")


def verify_score(x, m, prediction, atol=3e-5):
    """Independent CPU normalization. A tie takes the first flattened coordinate."""
    band = np.frombuffer(x, "<f4").reshape(m, W)
    support = np.arange(W)[None] + np.arange(m)[:, None] < m
    if not np.isfinite(band[support]).all() or not np.isneginf(band[~support]).all():
        raise ValueError("Invalid score support")
    index = int(np.argmax(band))
    left, offset = divmod(index, W)
    if prediction["left"] != left or prediction["right"] != left + 1 + offset:
        raise ValueError("Different maximizing address")
    scores = band[support].astype(np.float64)
    peak = scores.max()
    ties = int((peak == scores).sum())
    denom = np.exp(scores - peak).sum()
    prob = 1 / denom
    second = float(np.partition(scores, -2)[-2]) if len(scores) > 1 else -np.inf
    other = float(np.exp(second - peak) / denom)
    delta = float(max(abs(prob - prediction["probability"]), abs(other - prediction["runner_up"])))
    if not np.isfinite(delta) or delta > atol:
        raise ValueError("Inconsistent probabilities")
    return len(scores), ties, delta


def recover_raw(folder, summary, sources, replies, joint, render):
    total = Counter()
    keys = set()
    drift = 0.0
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(folder / "answers.zip"))
        scores = {k: stack.enter_context(open(folder / (k + ".logits"), "rb")) for k in trial.KEYS}
        for i, (s, row) in enumerate(zip(sources, replies, strict=True)):
            assert s["index"] == row["index"] == i
            assert all(s[k] == row[k] for k in ("source", "question", "view"))
            q, p = render(joint, s)
            assert (
                row["q_pixels"] == q.strip_labels().fingerprint
                and row["p_pixels"] == p.strip_labels().fingerprint
            )
            assert row["sizes"] == [len(q), len(p)]
            for arm, x in row["arms"].items():
                assert arm == x["arm"] and x["stop"] == "edge"
                path = x["surface"] + ".eqg"
                cols = old.packet(joint, p, x, archive.read(path))
                keys.add(path)
                raw = scores[arm].read(len(p) * W * 4)
                assert trial.earlier.cases.h(raw) == row["scores"][arm]
                length, ties, delta = verify_score(raw, len(p), x)
                total[arm] += 1
                total["scores"] += length
                total["ties"] += int(ties > 1)
                total["cells"] += len(cols)
                total["unnamed"] += len(x["anonymous"])
                drift = max(drift, delta)
            if not (i + 1) % 512:
                print(i + 1, total["scores"], drift, flush=True)
        for f in scores.values():
            assert not f.read(1)
        assert (
            keys == set(archive.namelist())
            and len(keys) == len(archive.namelist()) == summary["distinct"]
        )
    for name in trial.KEYS:
        assert total[name] == summary["counts"].get(name, 0)
    assert total["scores"] == summary["counts"]["legal"]
    assert total["cells"] == summary["counts"]["returned_glyphs"]
    assert total["unnamed"] == summary["counts"]["anonymous"]
    return dict(total, changed_locations=0, max_probability_difference=drift, distinct=len(keys))


def baseline():
    earlier.earlier()
    assert sha(earlier.OUT) == PRIOR and sha(earlier.OUT.parent / "verification.json") == CHECK
    info = read(earlier.OUT)
    trial_check = read(earlier.OUT.parent / "verification.json")
    assert trial_check["outcome"] == PRIOR and trial_check["freeze"] == info["freeze"]
    return list(load_rows(earlier.LEDGER, info["ledger"]))


def attributes(pred, passage, labels, pictures, spans, slot):
    item = earlier.parent.grade(
        pred, passage, passage, labels[slot], labels[1 - slot], pictures[slot], pictures[1 - slot]
    )
    return {
        k: v
        for k, v in item.items()
        if k not in ("reading_edits", "reading_characters", "changed", "spelling")
    } | earlier.overlap(item, spans[slot])


def apply(replies, joint):
    previous = baseline()
    assert sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    refs = read(old.sources.KEY)
    inputs = old.sources.inputs(old.pictures.data.SOURCES)
    face = old.marks.Face("eval")
    rows = []
    for source, reference in zip(inputs, refs, strict=True):
        doc = source["index"]
        assert doc == reference["index"]
        text = source["context"]
        labels = reference["labels"]
        spans = [earlier.occurrences(text, items) for items in labels]
        for j, view in enumerate(old.marks.KINDS):
            key = source["key"]
            drawings = [
                {old.marks.paint(joint, face, key, view, v).fingerprint for v in names}
                for names in labels
            ]
            page = old.marks.paint(joint, face, key, view, text).fingerprint
            for slot in (0, 1):
                i = len(rows)
                output = replies[i]
                oldrow = previous[i]
                assert i == doc * 6 + 2 * j + slot == oldrow["index"] == output["index"]
                assert (doc, slot, source["language"], source["track"], len(text), view) == tuple(
                    oldrow[k] for k in ("doc", "slot", "lang", "task", "length", "view")
                )
                assert page == output["p_pixels"] and output["view"] == view
                collected = {k: v for k, v in oldrow.items() if k != "arms"}
                arms = {a: oldrow["arms"][a] for a in PAST}
                for name, answer in output["arms"].items():
                    arms[name] = attributes(answer, text, labels, drawings, spans, slot)
                rows.append(collected | dict(arms=arms))
    assert len(rows) == len(replies) == len(previous) == 3078
    return rows


def summarize(rows):
    a = len(rows) // 2
    keys = tuple(rows[0]["arms"])
    assert (
        a > 0 and len({r["doc"] for r in rows}) == a and all(set(r["arms"]) == set(keys) for r in rows)
    )
    assert all(
        x["doc"] == y["doc"] and x["slot"] == 0 and y["slot"] == 1
        for x, y in zip(rows[::2], rows[1::2], strict=True)
    )
    out = {}
    arrays = {}
    for k in keys:
        values = [r["arms"][k] for r in rows]
        hits = arrays[k] = np.array([v["exact"] for v in values], dtype=bool).reshape(a, 2)
        pairs = list(zip(values[::2], values[1::2], strict=True))
        out[k] = {
            name: sum(v[name] for v in values)
            for name in (
                "exact",
                "literal",
                "normalized",
                "other",
                "collision",
                "valid",
                "unencoded",
                "touches",
                "contains",
                "inside",
            )
        }
        out[k].update(
            both=int(hits.all(1).sum()),
            neither=int((~hits.any(1)).sum()),
            swapped_both=sum(x["other"] and y["other"] for x, y in pairs),
            repeated=sum(x["sha256"] == y["sha256"] for x, y in pairs),
            exact_unnamed=sum(v["exact"] and v["unencoded"] for v in values),
            mean_iou=sum(v["overlap"] for v in values) / len(values),
        )
    generator = np.random.Generator(np.random.PCG64(SEED))
    draws = generator.integers(0, a, (DRAWS, a))
    comparisons = [("pages", k) for k in keys if k != "pages" and not k.endswith("-erased")]
    comparisons.extend([(k, k + "-erased") for k in trial.ARMS if k + "-erased" in arrays])
    diff = {}
    for name, base in comparisons:
        d = earlier.parent.compare(arrays[name], arrays[base], draws)
        d["changed"] = sum(r["arms"][name]["sha256"] != r["arms"][base]["sha256"] for r in rows)
        diff[name + "/" + base] = d
    return dict(articles=a, questions=2 * a, measures=out, differences=diff)


def decide(languages):
    groups = {}
    for lang in ("en", "zh"):
        v = languages[lang]["mixed"]
        out = v["measures"]
        d = v["differences"]
        names = ("random", "fast")
        groups[lang] = dict(
            transfer=all(d["pages/" + k]["paired"]["lower"] > 0 for k in names),
            gain=100 * (out["pages"]["exact"] - max(out[k]["exact"] for k in names))
            >= 5 * v["questions"],
            paired=out["pages"]["both"] >= max(out[k]["both"] for k in names),
            active=d["pages/pages-erased"]["single"]["lower"] > 0,
        )
    return dict(
        languages=groups,
        transfer=all(z["transfer"] for z in groups.values()),
        practical_numerical=all(z["gain"] and z["paired"] and z["active"] for z in groups.values()),
        application_replay_required=True,
    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    if OUT.exists() or LEDGER.exists():
        raise FileExistsError("Keep observed grades")
    seal, answers = trial.validate(pin)
    assert seal["surfaces"] == trial.earlier.first.SURFACES
    _, joint = trial.lexicon()
    verified = recover_raw(trial.FOLDER, seal, trial.inputs(), answers, joint, trial.earlier.cases.case)
    results = apply(answers, joint)
    tables = {}
    for group in ("all", "new", "repeat"):
        tables[group] = {}
        for lang in ("en", "zh"):
            tables[group][lang] = {}
            for view in old.marks.KINDS:
                selected = [
                    r
                    for r in results
                    if r["lang"] == lang and r["view"] == view and (group == "all" or r["task"] == group)
                ]
                tables[group][lang][view] = summarize(selected)
    assert [tables["all"][lang]["mixed"]["articles"] for lang in ("en", "zh")] == [188, 325]
    decision = decide(tables["all"])
    record = dict(
        freeze=pin,
        results=tables,
        decision=decision,
        verified=verified,
        ledger=save_rows(LEDGER, results),
        seed=SEED,
        draws=DRAWS,
        costs=receipt(cg, start),
        control=PRIOR,
        control_check=CHECK,
        code={
            p: sha(p)
            for p in (
                SCRIPT,
                earlier.SCRIPT,
                earlier.parent.SCRIPT,
                "research/grade_stream_visual_selection.py",
                "research/emit_stream_inline.py",
                "tests/test_grade_stream_page_quotation.py",
            )
        },
    )
    write(OUT, record)
    print(sha(OUT), verified, decision, record["costs"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
