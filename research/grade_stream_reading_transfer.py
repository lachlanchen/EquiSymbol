"""Score the frozen questions, glyph readings and native answers. No model calls."""

from collections import Counter, defaultdict
from time import perf_counter
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from rapidfuzz.distance import Levenshtein
import numpy as np

from research import emit_stream_reading_transfer as output
from research import project_stream_reading_transfer as source
from research import verify_stream_reading_transfer as review
from research.grade_stream_replies import read_score
from research.native_transfer import chrf
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

SEED = 928591
HERE = "research/grade_stream_reading_transfer.py"
OUT = source.PUBLIC / "result.json"
ITEMS = source.LOCAL / "scores"


def reference(articles):
    originals = source.panel.inputs(source.paper.sources.SOURCE)
    key = source.panel.KEY
    assert sha(key) == read(source.panel.REPORT)["references"]
    scored = read(key)
    assert len(scored) == len(originals)
    roster = source.parallel.confirm(source.EXAM)
    translations = {
        r["id"]: r for r in load_rows(source.parallel.GOLD, roster["truth"]) if r["task"] == "translate"
    }
    keys = {}
    for v in articles:
        k = v["index"]
        if v["task"] == "read":
            parent = originals[k]
            assert v["questions"] == parent["questions"] and parent["context"] == v["source"]
            assert scored[k]["index"] == k == parent["index"] and parent["family"] == v["unit"]
            groups = scored[k]["labels"]
            assert len(groups) == 2 and all(x in parent["context"] for g in groups for x in g)
        else:
            r = translations[v["request"]]
            assert r["language"] == v["lang"] and r["unit"] == v["unit"]
            groups = [r["answers"]]
            assert len(groups[0]) == 1
        for j, refs in enumerate(groups):
            keys[v["id"], j] = refs
    assert len(keys) == 600
    return keys


def scores(rows, articles, emissions, reference):
    table = {r["id"]: r for r in articles}
    generated = {(a["task"], a["key"]): a for a in emissions}
    for q in rows:
        r = table[q["id"]]
        task = q["task"]
        j = q["number"]
        target = reference[q["id"], j]
        a = generated[task, q["answer"]] if q["answer"] else None
        valid = a is not None and a["valid_utf8"]
        stopped = bool(valid and a["stop"] == "eos")
        content = a["text"].strip() if valid else ""
        result = dict(
            task=task,
            lang=r["lang"],
            source=r["origin"],
            id=q["id"],
            unit=r["unit"],
            number=j,
            arm=q["arm"],
            stop=a["stop"] if a else "unavailable",
            wire=a["wire"] if a else None,
            valid=int(valid),
            eos=int(stopped),
            nonempty=int(bool(content)),
            truncated=int(q["lost"] > 0),
            missing=int(a is None),
        )
        if task == "read":
            match, f1 = read_score(content, target, r["lang"])
            other = read_score(content, reference[q["id"], 1 - j], r["lang"])[0]
            result.update(
                exact=int(stopped and match),
                literal=int(stopped and any(content == val.strip() for val in target)),
                companion=int(stopped and other),
                f1=float(stopped * f1),
                verbatim=int(bool(content) and content in r["source"]),
            )
        else:
            other = reference[r["donor"], 0][0]
            result.update(
                chrf=chrf(content, target[0]),
                donor=chrf(content, other),
                exact=int(stopped and content == target[0].strip()),
            )
        yield result


def text_errors(rows, projection, chosen):
    seen = {(p["model"], p["address"]): p["text"] for p in projection}
    for r in rows:

        def evaluate(view, raw, hyp, missing):
            assert len(raw) > 0
            out = dict(
                id=r["id"],
                language=r["lang"],
                task=r["task"],
                view=view,
                glyphs=len(raw),
                predicted=len(hyp),
                edits=Levenshtein.distance(raw, hyp),
                exact=int(raw == hyp and not missing),
                missing=len(missing),
            )
            if view not in ("clean-projection", "noisy-projection", "clean-camera", "noisy-camera"):
                assert len(raw) == len(hyp)
                out.update(
                    literal=sum(
                        c == v and i not in missing
                        for i, (c, v) in enumerate(zip(raw, hyp, strict=True))
                    )
                )
            return out

        for k in output.NAMES:
            yield evaluate(k, r["source"], seen[k, r["print"]], set(r["missing"]))
        if r["task"] == "read":
            for key, text in zip(r["ask"], r["questions"], strict=True):
                yield evaluate("question", text, seen[chosen, key], set())
            for key, v in r["camera"].items():
                yield evaluate(key + "-camera", r["source"], v["transcript"] or "", set())
                yield evaluate(
                    key + "-projection", r["source"], seen[chosen, v["file"]] if v["file"] else "", set()
                )


def visual_scores(lines):
    tally = defaultdict(Counter)
    for r in lines:
        place = "/".join([r["task"], r["language"], r["view"]])
        tally[place].update(n=1, **{k: v for k, v in r.items() if k != "id" and isinstance(v, int)})
    for bucket in tally.values():
        bucket["cer"] = bucket["edits"] / bucket["glyphs"]
    return dict(tally)


def contrast(values):
    delta = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    draws = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
    return dict(
        n=len(delta),
        difference=float(delta.mean()),
        lower=float(np.quantile(draws, 0.025)),
        upper=float(np.quantile(draws, 0.975)),
        gains=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def tabulate(lines, winner):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in lines:
        task = r["task"]
        for key in (
            ["read/" + r["lang"]]
            if task == "read"
            else ["translate/" + r["lang"], "translate/" + r["lang"] + "/" + r["source"]]
        ):
            by[key][r["arm"]][r["unit"]].append(r)
    reports = {}
    for row, methods in by.items():
        units = sorted(methods["typed"])
        article = row.startswith("read/")
        expected = output.READ if article else output.MATS
        assert set(methods) == set(expected)
        measures = {}
        stats = {}
        for arm in expected:
            cases = methods[arm]
            assert sorted(cases) == units
            group = [x for unit in units for x in cases[unit]]
            assert all([v["number"] for v in cases[u]] == ([0, 1] if article else [0]) for u in units)
            effects = [
                int(all(v["exact"] for v in cases[u])) if article else cases[u][0]["chrf"] for u in units
            ]
            summary = {
                k: sum(x[k] for x in group)
                for k in ("eos", "missing", "truncated", "valid", "nonempty", "exact")
            }
            if article:
                for k in ("literal", "companion", "verbatim"):
                    summary[k] = sum(x[k] for x in group)
                summary.update(both=sum(effects), f1=sum(x["f1"] for x in group) / len(group))
            else:
                for k in ("chrf", "donor"):
                    summary[k] = sum(x[k] for x in group) / len(group)
            measures[arm] = np.asarray(effects)
            stats[arm] = dict(n=len(group), **summary)
        tests = [(winner, k) for k in ("reference", "typed", "omitted", "swapped")] + [
            ("field", "dense"),
            ("mentor", "field"),
        ]
        if article:
            tests += [("both", winner)] + [
                (k + "-projection", k + "-camera") for k in ("clean", "noisy")
            ]
        diff = {a + "_" + b: contrast(measures[a] - measures[b]) for a, b in tests}
        reports[row] = dict(units=len(units), arm=stats, contrast=diff)
    return reports


def main(pin, receipt_pin):
    start = perf_counter()
    unit = cpu()
    if ITEMS.exists() or OUT.exists():
        raise FileExistsError("Keep the first assessment")
    m, articles, req, emissions, projection = review.confirmed(pin, receipt_pin)
    selected = m["selected"]
    keys = reference(articles)
    answer = list(scores(req, articles, emissions, keys))
    visual = list(text_errors(articles, projection, selected))
    reports = tabulate(answer, selected)
    lifts = {
        task: all(
            reports[task + "/" + lang]["contrast"][selected + "_reference"]["lower"] > 0
            for lang in ("en", "zh")
        )
        for task in ("read", "translate")
    }
    with TemporaryDirectory(dir=source.LOCAL) as tmp:
        dest = Path(tmp)
        files = {
            f + ".jsonl.gz": save_rows(dest / (f + ".jsonl.gz"), r)
            for f, r in (("answers", answer), ("ink", visual))
        }
        dest.rename(ITEMS)
    result = dict(
        freeze=pin,
        confirmation=receipt_pin,
        script=sha(HERE),
        selected=selected,
        effects=reports,
        visual=visual_scores(visual),
        qualification=lifts,
        files=files,
        seed=SEED,
        draws=10000,
        cost=receipt(unit, start),
    )
    write(OUT, result)
    print(sha(OUT), selected, lifts, result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
