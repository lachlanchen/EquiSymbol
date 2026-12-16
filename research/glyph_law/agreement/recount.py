"""Independent grouped recount of both panels from addressed records and original conditions."""

from __future__ import annotations

from collections import defaultdict
import re
from time import perf_counter
import sys

import numpy as np

from research.glyph_law import inputs as src, retention as legacy
from research.glyph_law.agreement import material as m, diagnosis as d, emit
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows

ARMS = ("shared", "isolated", "first", "last")


def mark(raw, target, valid, stop):
    txt = raw.strip()
    if stop != "eos" or not valid:
        return txt, "bad_end"
    if txt == target:
        return txt, "exact"
    if re.fullmatch("[0-9]+", txt):
        return txt, "wrong_number"
    matches = re.search(r"(?<![0-9])" + re.escape(target) + r"(?![0-9])", txt)
    return txt, ("contains" if matches else "other")


def compare(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys(), (left.keys(), right.keys())
        for k in left:
            compare(left[k], right[k])
    elif isinstance(left, float):
        assert abs(left - right) < 1e-12
    else:
        assert left == right, (left, right)


def tally(rows):
    by = {}
    matrix = {}
    for row in rows:
        for key in ("all", row["operation"], row["width"], row["operation"] + "/" + row["width"]):
            groups = by.setdefault(key, {})
            family = groups.setdefault(row["family"], {})
            assert row["language"] not in family
            family[row["language"]] = row
    stats = {}
    for key, examples in by.items():
        detail = {}
        for arm in ARMS:
            pairs = dict.fromkeys(("both", "only_en", "only_zh", "neither", "same", "same_neither"), 0)
            pairs["families"] = len(examples)
            sides = {}
            for lang in ("en", "zh"):
                outcomes = dict.fromkeys(("bad_end", "exact", "wrong_number", "contains", "other"), 0)
                missed = dict.fromkeys(("width", "first", "last"), 0)
                for g in examples.values():
                    row = g[lang]
                    a = row["answers"][arm]
                    txt, outcome = mark(a["raw"], row["target"], a["valid"], a["stop"])
                    assert (txt, outcome) == (a["surface"], a["outcome"])
                    outcomes[outcome] += 1
                    if outcome == "wrong_number":
                        for tag, rule in (
                            ("width", len),
                            ("first", lambda v: v[0]),
                            ("last", lambda v: v[-1]),
                        ):
                            missed[tag] += int(rule(txt) == rule(row["target"]))
                sides[lang] = dict(
                    n=len(examples),
                    outcomes=outcomes,
                    wrong=missed,
                    run_upper=outcomes["contains"] + outcomes["exact"],
                )
            for family, example in examples.items():
                a, b = (example[lang]["answers"][arm] for lang in ("en", "zh"))
                word = tuple(
                    lang for lang, x in zip(("en", "zh"), (a, b), strict=True) if x["outcome"] == "exact"
                )
                pairs[
                    {(): "neither", ("en",): "only_en", ("zh",): "only_zh", ("en", "zh"): "both"}[word]
                ] += 1
                same = a["surface"] == b["surface"]
                pairs["same"] += int(same)
                pairs["same_neither"] += int(same and not word)
                if key == "all":
                    matrix.setdefault(family, {})[arm] = int(len(word) == 2)
            detail[arm] = dict(joint=pairs, **sides)
        stats[key] = detail
    n = len(matrix)
    values = np.array([[v[a] for a in ARMS] for v in matrix.values()], dtype=np.int8)
    # Contrast integer differences first, with one common vector of family counts per draw.
    rng = np.random.Generator(np.random.PCG64(8126605))
    draws = rng.integers(0, n, size=(10000, n))
    tests = {}
    for i, arm in enumerate(ARMS):
        for j, control in enumerate(ARMS[:i]):
            delta = values[:, i] - values[:, j]
            resampled = delta[draws].sum(axis=1) / n
            endpoints = np.percentile(resampled, [2.5, 97.5])
            tests[arm + "_minus_" + control] = dict(
                mean=float(delta.sum() / n),
                lo=float(endpoints[0]),
                hi=float(endpoints[1]),
                wins=int((delta == 1).sum()),
                losses=int((delta == -1).sum()),
            )
    return dict(n=n, by=stats, contrasts=tests)


def check_addressed(table, receipt, ret):
    old = read(d.PUBLIC.parent / "retention/result.json")
    oldlabels = {(r["family"], r["language"]): r for r in m.s.panel.verify()}
    verified = 0
    for a in ARMS:
        root, pins = (src.PUBLIC, old) if a == "shared" else (m.PUBLIC, ret)
        path = root / "retention" / (a + "-reading.json")
        voter = d.check(path, pins["readbacks"][a])
        for item in d.subset(legacy.path(a, "exam"), voter["readings"]["exam"]):
            row = table["old", item["uid"]]
            v = oldlabels[row["family"], row["language"]]
            assert (v["answer"], v["operation"], v["length"]) == (
                row["target"],
                row["operation"],
                row["width"],
            )
            original = item["answer"]
            score = row["answers"][a]
            assert all(original[k] == score[k] for k in ("raw", "valid", "stop"))
            assert original["hash"] == score["ink"]
            verified += 1
    material, arms = emit.closure(receipt["fresh"])
    assert material == receipt["source"]
    cert = m.check(material)
    truth = list(load_rows(m.TRUTH, cert["truth"]))
    source = emit.old.plan.Sources()
    frozen = emit.old.pen.visual.Interpreter.load(read(src.PUBLIC.parent / "fit.json")["replay"])
    qs = list(m.held(material))
    for a in ARMS:
        for q, v, r in zip(qs, truth, load_rows(emit.path(a), arms[a]["file"]), strict=True):
            assert q.uid == v["id"] == r["uid"]
            x = table["new", q.uid]
            assert x["family"] not in {k[0] for k in oldlabels}
            assert (
                all(x[k] == v[k] for k in ("family", "operation", "language"))
                and x["width"] == v["length"]
            )
            assert x["target"] == v["answer"]
            raw = emit.old.record.read(q.page, r["call"])
            original = legacy.reader.inspect(raw, frozen, source.joint.known)
            score = x["answers"][a]
            assert all(original[k] == score[k] for k in ("raw", "valid", "stop"))
            assert original["hash"] == score["ink"]
            verified += 1
    assert len(table) * 4 == verified
    return verified


def gate(report, ret, tr):
    records = report["panels"]

    def good(a, b):
        return all(r["contrasts"][a + "_minus_" + b]["lo"] > 0 for r in records.values())

    controls = {}
    for arm in ARMS[1:]:
        ok = all(
            r["by"]["all"][arm][lang]["outcomes"]["exact"]
            >= r["by"]["all"]["shared"][lang]["outcomes"]["exact"]
            for r in records.values()
            for lang in ("zh", "en")
        )
        conditions = ret["decisions"][arm]["conditions"]
        assert len(conditions) == 28
        for key, y in conditions.items():
            tag, base = key.rsplit("_vs_", 1)
            b = ret["statistics"][tag]
            p, q = (b["sums"][k][b["criterion"]] for k in (arm, base))
            assert (50 * (p - q) >= -b["n"]) == y
        retained = all(conditions.values())
        macro = tr["estimates"]["macro"]["differences"]
        stable = macro[arm + "_minus_shared"]["lo"] > -0.02
        precise = macro[arm + "_minus_dense"]["lo"] > -0.02
        for base in ("address", "repeat"):
            precise &= macro[arm + "_minus_" + base]["lo"] > 0
        for name, record in tr["groups"].items():
            tests = tr["estimates"][name]["differences"]
            stable &= tests[arm + "_minus_shared"]["mean"] >= -0.02
            precise &= 10 * record["arms"][arm]["scores"]["ended"] >= 9 * record["n"]
            precise &= tests[arm + "_minus_" + arm + "_mismatch"]["lo"] > 0
            for base in ("address", "repeat"):
                precise &= tests[arm + "_minus_" + base]["mean"] >= -0.02
        bilingual = good(arm, "shared")
        controls[arm] = dict(
            bilingual=bilingual,
            languages=ok,
            retention=retained,
            translation=stable,
            original_translation=stable and precise,
            eligible_for_replay=bilingual and ok and retained and stable and precise,
        )
    return dict(
        practice=good("isolated", "shared"),
        alignment=all(good("last", a) for a in ARMS[:-1]),
        controls=controls,
    )


def main(pin):
    t = perf_counter()
    owner = src.bounds(8, False)
    dest = m.PUBLIC / "recount.json"
    if dest.exists():
        raise FileExistsError(dest)
    result = d.check(m.PUBLIC / "result.json", pin)
    assert result["protocol"] == m.PROTOCOL
    ret, tr = (
        d.check(m.PUBLIC / k / "result.json", result["inputs"][label])
        for k, label in (("retention", "retention"), ("translations", "translation"))
    )
    groups = defaultdict(list)
    records = {}
    for item in load_rows(m.HOME / "numbers.jsonl.gz", result["judgments"]):
        groups[item["panel"]].append(item)
        records[item["panel"], item["id"]] = item
    assert len(records) == sum(map(len, groups.values()))
    count = check_addressed(records, result, ret)
    tables = {k: tally(v) for k, v in groups.items()}
    compare(tables, result["panels"])
    compare(gate(result, ret, tr), result["decision"])
    cost = src.receipt(owner, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        dest,
        dict(
            source=pin,
            code=sha(__file__),
            groups=sum(len(v["by"]) * len(ARMS) for v in tables.values()),
            panels={k: v["n"] for k, v in tables.items()},
            arms=ARMS,
            comparisons=12,
            observations=count,
            grades_verified=True,
            cost=cost,
        ),
    )
    print("terminal", sha(dest), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
