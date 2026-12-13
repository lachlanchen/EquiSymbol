"""Reconstruct each answer and compare against the same question before seeing the page."""

from __future__ import annotations
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from research import grade_stream_dispatch as base, emit_stream_article_signal as run
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

PRIOR = "c72e1e2e87fcf3b5e96df42000aedd48966c1b3568fc3f6f69b73a956588bf18"
RESULT = run.RELEASE.with_name("result.json")
LOCAL = run.PRIVATE / "graded"
SEED = 125393


def bindings():
    if not __debug__ or sha(base.RESULT) != PRIOR:
        raise ValueError("Missing matched initial choices")
    initial = read(base.RESULT)
    assert initial["freeze"] == run.BASE and initial["bindings"] == base.anchors()
    return initial["bindings"] | {
        str(f): sha(f)
        for f in (
            base.RESULT,
            "research/grade_stream_article_signal.py",
            "research/emit_stream_article_signal.py",
            run.RELEASE,
            run.fit.ARTIFACT,
        )
    }


def compare(current, earlier, k):
    views = {}
    original = {base.main_key(r): r for r in earlier if r["cohort"] == k}
    rows = [r for r in current if r["cohort"] == k]
    assert len(original) == len(rows)
    for v in dict.fromkeys(r["selection"] for r in rows):
        candidate = [r for r in rows if r["selection"] == v]
        control = [original[base.main_key(r)] for r in candidate]
        names, answers = base.before.group_shape(candidate, k)
        same, old = base.before.group_shape(control, k)
        assert names == same
        n = len(names)
        samples = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(10000, n))
        views[v] = {}
        for j, lang in enumerate(("all",) if k in ("dev", "test") else ("en", "zh")):
            a = answers["main"][:, j, :].all(1)
            b = old["main"][:, j, :].all(1)
            views[v][lang] = base.before.interval(a, b, samples) | dict(
                initial=int(b.sum()), revised=int(a.sum())
            )
    return views


def decision(metrics, differences):
    prior = base.decision(
        metrics, read(base.before.RESULT)["metrics"], read(base.before.old.RESULT)["metrics"]
    )
    contrast = list(differences["fresh"]["consult"].values())
    assert len(contrast) == 2
    flags = dict(
        prior["checks"],
        paired_gain=any(c["interval"][0] > 0 for c in contrast),
        retained=all((c["initial"] - c["revised"]) * 50 <= c["n"] for c in contrast),
    )
    return dict(checks=flags, approved_for_browser=all(flags.values()), promotion_requires_browser=True)


def main(pin):
    start = perf_counter()
    cg = cpu()
    fixed = bindings()
    assert not RESULT.exists() and not LOCAL.exists()
    freeze, sources, traces, route = run.verify(pin)
    joint = base.docs.language()[1]
    with TemporaryDirectory(dir=run.PRIVATE) as temp:
        path = Path(temp)
        outputs = {p: base.resolve(joint, p, sources[p], traces[p], path) for p in run.PACKS}
        rows, meta = base.grade(sources, outputs, traces)
        baseline = base.existing()
        original = list(load_rows(base.LOCAL / "ledger.jsonl.gz", read(base.RESULT)["grades"]))
        assert len(rows) == len(original) == 15616 and len(baseline) == 3 * len(rows)
        changes = 0
        for a, b in zip(rows, original, strict=True):
            assert base.main_key(a) == base.main_key(b) and a["reply"] == b["reply"]
            p = "fresh" if a["cohort"] in ("fresh", "plain") else "original"
            image = route[p][a["reply"]]
            assert b["route"] == image["initial"] and a["route"] == image["selected"]
            if b["route"] == a["route"]:
                assert a == b
            else:
                changes += 1
        metrics = {k: base.pairwise(rows, baseline, k) for k in base.ROSTERS}
        delta = {k: compare(rows, original, k) for k in base.ROSTERS}
        action = decision(metrics, delta)
        data = save_rows(path / "ledger.jsonl.gz", rows)
        assert fixed == bindings()
        path.rename(LOCAL)
    obj = dict(
        bindings=fixed,
        freeze=pin,
        fit=freeze["fit"],
        grades=data,
        n=len(rows),
        changes=changes,
        replay={k: v[-1] for k, v in outputs.items()},
        **meta,
        metrics=metrics,
        decision=action,
        seed=SEED,
        prior_seed=base.SEED,
        contrasts=delta,
        cost=receipt(cg, start),
    )
    write(RESULT, obj)
    print("terminal", sha(RESULT), action, delta["fresh"]["consult"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
