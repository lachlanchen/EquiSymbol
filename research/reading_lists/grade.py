"""Join the original annotations only after independent verification."""

import math
import sys
from collections import defaultdict
import numpy as np
from research.answer_sets import grade as baseline, sources, pictures
from . import study as s, seal
from .study import c, old

REFERENCE = "aa0ef0de04a50c12a51a67e5f6dfdb22ff7f2eab4d490004476f8d072cb32c9d"
LEDGER = "scores.jsonl.gz"
ACTIONS = ("mode", "parts", "existence", "required")
VIEWS = pictures.VIEWS
DRAWS = 10000
STATS = ("exact", "f1")
BINS = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, float("inf"))


def reachable(passage, refs):
    # Search in a sequence of complete case-folded characters. Endpoints
    # must be original character boundaries. The 96 limit counts real
    # spaces and punctuation, even when normalization will discard them.
    accepted = set()
    for alt in refs:
        accepted.update(map(sources.norm, alt))
    chunks = [sources.fold(t) for t in passage]
    assert "".join(chunks) == sources.fold(passage)
    positions = defaultdict(list)
    marks = ".,!。！？"
    for k, t in enumerate(chunks):
        head = t.lstrip(marks)
        if head:
            positions[head[0]].append(k)
    found = set()
    for phrase in accepted:
        if phrase == "":
            if any(not x.strip(marks) for x in chunks):
                found.add("")
            continue
        for start in positions[phrase[0]]:
            data = ""
            for j in range(start, min(len(chunks), start + 96)):
                data += chunks[j]
                word = data.strip(marks)
                if word == phrase:
                    assert sources.norm(passage[start : j + 1]) == phrase
                    found.add(phrase)
                    break
                if not phrase.startswith(word):
                    break
            if phrase in found:
                break
    return found


def ceiling(passage, refs):
    reachable_items = reachable(passage, refs)
    sizes = [set(map(sources.norm, a)) for a in refs]
    counts = [len(a) for a in sizes]
    joint = [len(a & reachable_items) for a in sizes]
    best = max(
        2 * k / (n + k) if n else 1.0 for k, n in zip(joint, counts, strict=True)
    )
    return dict(
        low=min(counts),
        high=max(counts),
        f1=best,
        exact=best == 1,
        terms=len(set.union(*sizes)),
        accessible=len(reachable_items),
    )


def evaluate(record, passage, refs):
    values = {}
    it = record["items"]
    z = record["policy"]
    for key in ACTIONS:
        observed = projected = None
        if it is not None:
            take = it[: z["sizes"][key]]
            observed = [r["text"] for r in take]
            projected = ["".join(passage[k] for k in r["source"]) for r in take]
        a = baseline.score(observed, refs)
        b = baseline.score(projected, refs)
        values[key] = dict(a, projected_f1=b["f1"], projected_exact=b["exact"])
    return dict(
        scores=values,
        mean=z["mean"] if z else None,
        truth=None
        if z is None
        else {
            key: dict(f1=z["f1"][key], exact=math.exp(z["log_exact"][key]))
            for key in ACTIONS
        },
    )


def records(pin):
    gate = s.read("seal", pin)
    assert gate["verified"]
    run = s.read("read", gate["read"])
    assert run["prior"] == s.READ
    ref = old.read("result", REFERENCE)
    assert ref["seal"] == s.STOCK
    previously, roster, pages = baseline.archive(s.STOCK)
    annotations = list(old.rows(roster, sources.REF))
    rows = []
    for page, labels, x in zip(
        pages, annotations, old.rows(ref, baseline.LEDGER), strict=True
    ):
        assert page["id"] == labels["id"] == x["id"]
        keep = baseline.block(page, labels)
        assert all(keep[k] == x[k] for k in keep)
        limit = ceiling(page["passage"], labels["refs"])
        assert limit["low"] == x["parts"]
        rows.append(
            dict(
                **keep,
                ceiling=limit,
                conditional=x["conditional"],
                single=x["scores"]["pooled"]["clean"]["single"],
                views={},
                former=x["scores"]["pooled"],
            )
        )
    for (item, passage, _), r in zip(
        pictures.pairs(pages), s.rows(gate, seal.OUT), strict=True
    ):
        assert all(r[k] == v for k, v in item.items())
        k = item["mode"]
        j = item["ordinal"]
        sample = rows[j]
        outcome = evaluate(r, passage["passage"], annotations[j]["refs"])
        comp = sample["former"][k]["pooled"]
        if r["error"] and r["error"] != "unsupported":
            outcome["limit"] = True
            outcome["scores"]["mode"] = {
                key: comp[key] for key in outcome["scores"]["mode"]
            }
        else:
            assert all(v == comp[key] for key, v in outcome["scores"]["mode"].items())
        sample["views"][k] = outcome
    for x in rows:
        del x["former"]
        assert sorted(x["views"]) == sorted(VIEWS)
    return rows


def select(x, a):
    if a in ("single", "conditional"):
        return x[a]
    return x["views"][a if a in VIEWS else "clean"]["scores"][
        "parts" if a in VIEWS else a
    ]


def contrasts(past):
    for key in (
        "mode",
        "single",
        "passage",
        "question",
        "jpeg",
        "typed",
        "existence",
        "required",
    ):
        yield "parts-" + key, "parts", key
    if past:
        yield "parts-conditional", "parts", "conditional"


def paired(rows, past, draws=DRAWS):
    comp = list(contrasts(past))
    cols = [(a, b, k) for _, a, b in comp for k in STATS]
    values = np.array(
        [
            [float(select(x, a)[k]) - float(select(x, b)[k]) for a, b, k in cols]
            for x in rows
        ]
    )
    mapping = {}
    original = np.array([mapping.setdefault(x["group"], len(mapping)) for x in rows])
    m = len(mapping)
    counts = np.bincount(original, minlength=m)
    sums = np.zeros((m, len(cols)))
    np.add.at(sums, original, values)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    sims = []
    for i in range(0, draws, 100):
        idx = rng.integers(m, size=(min(100, draws - i), m))
        sims.append(sums[idx].sum(axis=1) / counts[idx].sum(axis=1, keepdims=True))
    ci = np.quantile(np.concatenate(sims), [0.025, 0.975], axis=0, method="linear").T

    def one(j):
        v = values[:, j]
        return dict(
            delta=math.fsum(v) / len(rows),
            gains=int((v > 0).sum()),
            losses=int((v < 0).sum()),
            ci=ci[j].tolist(),
        )

    return {
        name: {k: one(2 * j + i) for i, k in enumerate(STATS)}
        for j, (name, _, _) in enumerate(comp)
    }


def calibration(rows):
    valid = [x for x in rows if x["views"]["clean"]["mean"] is not None]
    if not valid:
        return dict(n=0)

    def average(group):
        n = len(group)
        by_mode = {}
        for key in ACTIONS:
            by_mode[key] = {
                k: [
                    math.fsum(x["views"]["clean"]["truth"][key][k] for x in group) / n,
                    math.fsum(select(x, key)[k] for x in group) / n,
                ]
                for k in STATS
            }
        return dict(
            n=n,
            mean=math.fsum(x["views"]["clean"]["mean"] for x in group) / n,
            smallest=math.fsum(x["ceiling"]["low"] for x in group) / n,
            largest=math.fsum(x["ceiling"]["high"] for x in group) / n,
            predicted_observed=by_mode,
        )

    out = average(valid)
    out["bins"] = {}
    for lo, hi in zip(BINS, BINS[1:]):
        subset = [x for x in valid if lo <= x["views"]["clean"]["mean"] < hi]
        if subset:
            out["bins"][str(lo)] = average(subset)
    return out


def report(rows, label):
    n = len(rows)
    past = all(x["conditional"] for x in rows)
    full = label.split("/")[1] in {
        "many",
        "all",
        "empty",
        "old-many",
        "many-first",
        "many-confirmation",
        "many-new",
        "expanded",
        "old-singleton",
    }
    scores = {
        m: {
            name: baseline.merge([x["views"][m]["scores"][name] for x in rows])
            for name in ACTIONS
        }
        for m in (VIEWS if full else ("clean",))
    }
    return dict(
        n=n,
        clusters=len({x["group"] for x in rows}),
        ceiling=dict(
            exact=sum(x["ceiling"]["exact"] for x in rows),
            f1=math.fsum(x["ceiling"]["f1"] for x in rows) / n,
            terms=sum(x["ceiling"]["terms"] for x in rows),
            accessible=sum(x["ceiling"]["accessible"] for x in rows),
            printable=sum(x["printable"] for x in rows),
        ),
        single=baseline.merge([x["single"] for x in rows]),
        conditional=baseline.merge([x["conditional"] for x in rows]) if past else None,
        calibration=calibration(rows) if full else None,
        scores=scores,
        comparisons=paired(rows, past) if full else None,
    )


def decision(data):
    tests = {}
    for lang, n in (("en", 653), ("zh", 1038)):
        many = data[lang + "/many"]
        assert many["n"] == n
        tests[lang + "/score"] = many["scores"]["clean"]["parts"]["f1"] >= 0.35
        for ctrl in ("mode", "passage", "question", "single"):
            tests[lang + "/" + ctrl] = (
                many["comparisons"]["parts-" + ctrl]["f1"]["ci"][0] > 0
            )
        tests[lang + "/retention"] = (
            many["comparisons"]["parts-mode"]["exact"]["ci"][0] > -0.03
        )
        for group, num in (
            ("many-first", 160),
            ("many-confirmation", 96),
            ("old-many", 256),
        ):
            hist = data[lang + "/" + group]
            assert hist["n"] == num
            tests[lang + "/" + group] = (
                hist["comparisons"]["parts-conditional"]["exact"]["ci"][0] > 0
            )
    blank = data["en/empty"]
    assert blank["n"] == 653
    tests["empty"] = blank["scores"]["clean"]["parts"]["accuracy"] >= 0.50
    return dict(checks=tests, qualified=all(tests.values()))


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "seal.py",
        s.R / "grade.py",
        old.R / "grade.py",
        old.R / "sources.py",
        c.check(s.path("seal"), pin),
        c.check(old.path("result"), REFERENCE),
    )
    rows = records(pin)
    groups = defaultdict(list)
    for x in rows:
        for k in baseline.populations(x):
            groups[k].append(x)
    results = {k: report(v, k) for k, v in sorted(groups.items())}
    verdict = decision(results)
    print(verdict, flush=True)
    files = {LEDGER: c.rows(s.W / LEDGER, rows)}
    size = sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file())
    assert size < 15 << 30
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        files=files,
        decision=verdict,
        reports=results,
        draws=DRAWS,
        seed=s.SEED,
        study_bytes=size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
