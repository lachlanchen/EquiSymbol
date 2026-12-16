"""Grade the two language questions jointly; keep the old and new families separate."""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter
import sys

import numpy as np

from research.glyph_law import inputs as src, retention as legacy
from research.glyph_law import continued_translation as trans, continued_retention as ret
from research.glyph_law.agreement import diagnosis as d, emit, material as m, sampler as s
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

RESULT = m.PUBLIC / "result.json"
LEDGER = m.HOME / "numbers.jsonl.gz"
TRANSLATIONS = "1b435b493a4219dd6c18bbe149ec660e5f5835e7491d3b786f735ff6cf879b54"
SYSTEMS = emit.SYSTEMS
COMPARISONS = tuple((a, b) for i, a in enumerate(SYSTEMS) for b in SYSTEMS[:i])


def original(review):
    panel = d.check(d.ROOT / "exams/replies.json", d.ROSTER)
    assert panel["pins"][str(s.panel.PANEL)] == sha(s.panel.PANEL)
    source = d.subset(d.LOCAL / "exams/open/material.jsonl.gz", panel["questions"])
    earlier = d.check(d.PUBLIC.parent / "retention/result.json", d.RETENTION)
    truth = {(x["family"], x["language"]): x for x in s.panel.verify()}
    items = []
    for q in source:
        v = truth[q["unit"], q["language"]]
        assert v["request"] == q["text"] and v["operation"] == q["op"] and v["length"] == q["band"]
        items.append(dict(v, id=q["id"]))
    outputs = {}
    for a in SYSTEMS:
        root, summary = (src.PUBLIC, earlier) if a == "shared" else (m.PUBLIC, review)
        report = d.check(root / "retention" / (a + "-reading.json"), summary["readbacks"][a])
        assert report["arm"] == a and report["freeze"] == summary["freeze"]
        raw = d.subset(legacy.path(a, "exam"), report["readings"]["exam"])
        results = d.subset(legacy.path(a, "exam-grades"), report["ledgers"]["exam"])
        for v, x, y in zip(items, raw, results, strict=True):
            assert v["id"] == x["uid"] == y["id"]
            assert v["language"] == y["tag"] and y["task"] == "numbers"
            correct = d.classify(x["answer"], v["answer"])[1] == "exact"
            assert correct == y["grades"]["writer"]["exact"]
        outputs[a] = raw
    assert len(items) == 1280
    return records("old", items, outputs)


def records(panel, items, outputs):
    rows = []
    assert all(len(v) == len(items) for v in outputs.values())
    for i, v in enumerate(items):
        grades = {}
        for a in SYSTEMS:
            row = outputs[a][i]
            assert row["uid"] == v["id"]
            answer = row["answer"]
            text, tag = d.classify(answer, v["answer"])
            grades[a] = dict(
                surface=text,
                outcome=tag,
                stop=answer["stop"],
                valid=answer["valid"],
                ink=answer["hash"],
                raw=answer["raw"],
            )
        rows.append(
            dict(
                panel=panel,
                id=v["id"],
                family=v["family"],
                operation=v["operation"],
                language=v["language"],
                width=v["length"],
                target=v["answer"],
                answers=grades,
            )
        )
    return rows


def additional(material, reports):
    source = emit.old.plan.Sources()
    frozen = emit.old.pen.visual.Interpreter.load(read(src.PUBLIC.parent / "fit.json")["replay"])
    questions = list(m.held(material))
    predictions = {}
    for a in SYSTEMS:
        answers = load_rows(emit.path(a), reports[a]["file"])
        predictions[a] = [
            legacy.visit(q, x, source, frozen, None) for q, x in zip(questions, answers, strict=True)
        ]
    target = list(load_rows(m.TRUTH, m.check(material)["truth"]))
    return records("new", target, predictions)


def groups(rows):
    pairs = defaultdict(dict)
    for v in rows:
        group = pairs[v["family"]]
        if v["language"] in group:
            raise ValueError("Repeated question")
        group[v["language"]] = v
    for group in pairs.values():
        a, b = group["en"], group["zh"]
        assert all(a[k] == b[k] for k in ("operation", "width", "target", "family"))
    assert len(pairs) * 2 == len(rows)
    return list(pairs.values())


def sample(scores, *, draws=10000):
    n = len(scores)
    rng = np.random.Generator(np.random.PCG64(s.SEEDS[4]))
    assert scores.shape == (n, len(SYSTEMS)) and n > 0
    # One resample of complete fact families serves all six comparisons.
    means = np.empty((draws, len(SYSTEMS)))
    for start in range(0, draws, 100):
        count = min(100, draws - start)
        indices = rng.integers(n, size=(count, n))
        means[start : start + count] = scores[indices].mean(1)
    tests = {}
    for a, b in COMPARISONS:
        i, j = SYSTEMS.index(a), SYSTEMS.index(b)
        diff = scores[:, i].astype(int) - scores[:, j].astype(int)
        lo, hi = np.quantile(means[:, i] - means[:, j], [0.025, 0.975])
        tests[a + "_minus_" + b] = dict(
            mean=float(diff.mean()),
            lo=float(lo),
            hi=float(hi),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
        )
    return tests


def summarize(rows):
    pairs = groups(rows)
    values = np.array(
        [
            [all(r["answers"][a]["outcome"] == "exact" for r in g.values()) for a in SYSTEMS]
            for g in pairs
        ]
    )
    blocks = defaultdict(list)
    for pair in pairs:
        v = pair["en"]
        for key in ("all", v["operation"], v["width"], v["operation"] + "/" + v["width"]):
            blocks[key].append(pair)
    by = {}
    for k, b in sorted(blocks.items()):
        by[k] = {}
        for a in SYSTEMS:
            cases = [
                {
                    lang: (v["answers"][a]["surface"], v["answers"][a]["outcome"], v["target"])
                    for lang, v in g.items()
                }
                for g in b
            ]
            by[k][a] = dict(
                joint=d.pairs(cases), **{lang: d.tally([v[lang] for v in cases]) for lang in s.LANG}
            )
    assert all(values[:, i].sum() == by["all"][a]["joint"]["both"] for i, a in enumerate(SYSTEMS))
    return dict(n=len(pairs), by=by, contrasts=sample(values))


def decision(panels, retention, translation):
    def beats(a, b):
        return all(r["contrasts"][a + "_minus_" + b]["lo"] > 0 for r in panels.values())

    def exact(r, a, lang):
        return r["by"]["all"][a][lang]["outcomes"]["exact"]

    actions = {}
    for arm in m.ARMS:
        ok = all(
            exact(r, arm, lang) >= exact(r, "shared", lang) for r in panels.values() for lang in s.LANG
        )
        preserved = retention["decisions"][arm]["passed"]
        tr = translation["decision"][arm]
        actions[arm] = dict(
            bilingual=beats(arm, "shared"),
            languages=ok,
            retention=preserved,
            translation=tr["retained"],
            original_translation=tr["passed"],
            eligible_for_replay=ok and preserved and beats(arm, "shared") and tr["passed"],
        )
    return dict(
        practice=beats("isolated", "shared"),
        alignment=all(beats("last", a) for a in ("first", "isolated", "shared")),
        controls=actions,
    )


def main(fresh, retention, translation):
    start = perf_counter()
    cg = src.bounds(8, False)
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError("Retain frozen answer grades")
    material, records = emit.closure(fresh)
    keep = d.check(m.PUBLIC / "retention/result.json", retention)
    tr = d.check(m.PUBLIC / "translations/result.json", translation)
    assert keep["prior"] == d.RETENTION and tr["prior"] == TRANSLATIONS
    assert keep["code"] == sha(ret.__file__) and tr["code"] == sha(trans.__file__)
    for task, pin in (("retention", keep["freeze"]), ("translations", tr["source"])):
        _, used = emit.STUDY.check(task, pin)
        assert all(used[a]["model"] == records[a]["weights"] for a in SYSTEMS)
    old = original(keep)
    new = additional(material, records)
    assert {x["family"] for x in old}.isdisjoint(v["family"] for v in new)
    key = save_rows(LEDGER, old + new)
    panels = dict(old=summarize(old), new=summarize(new))
    assert panels["new"]["n"] == m.check(material)["held"]["families"]
    for a in SYSTEMS:
        for lang in s.LANG:
            actual = panels["old"]["by"]["all"][a][lang]["outcomes"]["exact"]
            assert actual == keep["statistics"]["numbers/" + lang]["sums"][a]["exact"]
    gate = decision(panels, keep, tr)
    cost = src.receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        RESULT,
        dict(
            protocol=m.PROTOCOL,
            source=material,
            fresh=fresh,
            inputs=dict(retention=retention, translation=translation),
            code=sha(__file__),
            diagnosis=sha(d.__file__),
            panels=panels,
            judgments=key,
            decision=gate,
            cost=cost,
            seed=s.SEEDS[4],
            draws=10000,
        ),
    )
    print("terminal", sha(RESULT), gate, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
