"""Independent source-order, literal matching, original boxes and interval recount."""

from collections import defaultdict
import re
import string
import sys
import numpy as np
from . import origin, select, study as s, emit, grade, render
from .study import c


def official(s):
    clean = "".join(a for a in (s or "").lower() if a not in string.punctuation)
    return re.sub(r"\bthe\b|\ban\b|\ba\b", " ", clean).split()


def one(source, refs, event, frame):
    if event["stop"] == "unavailable":
        return np.zeros(4)
    p = event["answer"]["text"]
    terms = official(p)
    focus = set()
    if frame is not None and event["word"] is None:
        for i, (x, y, _, _) in enumerate(frame["boxes"]):
            if not source[i].isspace() and any(
                a <= x < u and b <= y < v for a, b, u, v in event["boxes"]
            ):
                focus.add(i)
    values = [0.0, 0.0, 0.0, 1.0]
    if p and p.strip():
        for annotated in refs:
            gold = "".join(k if not k.isspace() else " " for k in annotated["text"])
            loc = annotated["answer_start"]
            if not gold.strip():
                continue
            b = official(gold)
            same = sum(min(terms.count(w), b.count(w)) for w in set(terms))
            if same:
                values[0] = max(values[0], same * 2 / (len(b) + len(terms)))
            if terms != b:
                continue
            values[1] = 1.0
            if not focus or loc < 0 or not source.startswith(gold, loc):
                continue
            truth = {idx for idx in range(loc, loc + len(gold)) if source[idx].strip()}
            match = len(focus.intersection(truth))
            if match and match / len(truth) >= 0.8 and match / len(focus) >= 0.8:
                values[2] = 1.0
    return np.array(values)


def rederive(pin):
    receipt, answers, media, study = grade.join(pin)
    roster = list(s.rows(study, select.SOURCES))
    originals = {name: origin.original(name) for name in ("wiki", "reddit")}
    geometry = {
        (r["id"], r["view"]): r["items"][0] for r in s.rows(media, render.GEOMETRY)
    }
    n = len(roster)
    table = np.full((n, 2, 5, 2, 5), np.nan)
    total = 0
    for attempt in s.rows(answers, emit.LOG):
        i = attempt["position"]
        row = roster[i]
        key, face = attempt["arm"], attempt["view"]
        paper = originals[row["corpus"]][row["document"]]["paragraphs"][
            row["paragraph"]
        ]
        assert re.sub(r"\s", " ", paper["context"]) == row["passage"]
        coord = None if key in {"displaced", "clean"} else geometry[row["id"], face]
        for view in render.VIEWS if key == "clean" else [face]:
            dest = table[i, render.VIEWS.index(view), grade.ARMS.index(key)]
            assert np.isnan(dest).all()
            for j, event in enumerate(attempt["events"]):
                gold = paper["qas"][j]["answers"]
                dest[j, :4] = one(row["passage"], gold, event, coord)
            dest[:, 4] = dest[:, 1].prod()
        total += 2
    assert total == n * 18 and np.isfinite(table).all()
    return table, roster


def recount(rows, ledger, results):
    assert grade.CORE == ("f1", "exact", "physical", "answered", "both")
    rng = np.random.Generator(np.random.PCG64(30270116))
    matrices = []
    for name in ("wiki", "reddit"):
        clusters = defaultdict(list)
        for i, row in enumerate(rows):
            if row["corpus"] == name:
                clusters[row["cluster"]].append(i)
        k = len(clusters)
        positions = sorted(clusters)
        draws = rng.integers(0, k, size=(10_000, k))
        count = np.stack([np.bincount(r, minlength=k) for r in draws])
        local = np.zeros((10_001, len(rows)))
        for j, g in enumerate(positions):
            local[1:, clusters[g]] = count[:, j, None]
        idx = [x for ids in clusters.values() for x in ids]
        local[0, idx] = 1.0
        assert {"groups": k, "paragraphs": len(idx)} == results["sample"][name]
        matrices.append((name, local / local.sum(1)[:, None], len(idx)))
    pooled = sum(w * n for _, w, n in matrices) / len(rows)
    matrices.append(("all", pooled, len(rows)))
    drifts = []
    for name, w, _ in matrices:
        for j, kind in enumerate((*render.VIEWS, "all")):
            trial = ledger[:, j] if j < 2 else ledger.mean(1)
            # Densely multiply per-paragraph totals by the count of its sampled group.
            values = (w @ trial.sum(2).reshape(len(rows), 25) / 2).reshape(10_001, 5, 5)
            summary = results["results"][name][kind]
            for stat, curves in (
                ("estimate", values),
                ("delta", values[:, :1] - values),
            ):
                for a, arm in enumerate(grade.ARMS):
                    if stat == "delta" and not a:
                        continue
                    for k, metric in enumerate(grade.CORE):
                        items = summary[stat][arm][metric]
                        v = curves[:, a, k]
                        lo, hi = np.percentile(v[1:], [2.5, 97.5])
                        assert set(items) == {"value", "lo", "hi"}
                        drifts.extend(
                            [
                                abs(v[0] - items["value"]),
                                abs(lo - items["lo"]),
                                abs(hi - items["hi"]),
                            ]
                        )
    assert len(drifts) == 3 * 3 * 9 * 5 * 3 and max(drifts) < 1e-11
    return max(drifts)


def eligible(table):
    counts = table["sample"]
    pools = table["results"]
    d = pools["all"]["all"]
    delta = d["delta"]
    return bool(
        counts["wiki"]["groups"] >= 36
        and counts["reddit"]["groups"] >= 72
        and min(
            delta[k][metric]["lo"]
            for k, metric in [
                ("displaced", "f1"),
                ("region", "physical"),
                ("region", "f1"),
            ]
        )
        > 0
        and d["estimate"]["stream"]["answered"]["value"] >= 0.95
        and delta["clean"]["f1"]["lo"] > -0.06
        and min(
            pools[key]["all"]["delta"]["region"]["f1"]["value"]
            for key in ("wiki", "reddit")
        )
        >= 0
    )


def main(pin):
    t, b = s.begin(
        "check", s.R / "verify.py", s.R / "grade.py", c.check(s.path("result"), pin)
    )
    r = s.read("result", pin)
    matrix, rows = rederive(r["seal"])
    ledger = list(s.rows(r, grade.LEDGER))
    assert [p["id"] for p in rows] == [p["id"] for p in ledger]
    assert np.array_equal(matrix, grade.pack(ledger)[..., :5])
    mx = recount(rows, matrix, r["values"])
    ok = eligible(r["values"])
    assert ok == r["qualifies"] == all(r["gates"].values())
    files = sum(p.stat().st_size for p in s.W.rglob("*") if p.is_file())
    assert files <= 8 << 30
    s.finish(
        "check",
        t,
        b,
        result=pin,
        sessions=len(rows) * 9,
        answers=len(rows) * 18,
        scores=matrix.size,
        intervals=405,
        drift=mx,
        bytes_used=files,
        verified=True,
        qualifies=ok,
    )
    print(ok, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
