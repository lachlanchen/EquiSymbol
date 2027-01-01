"""Identity, packet integrity, blocked data join and article-level uncertainty."""

from collections import Counter, defaultdict
import sys
from zipfile import ZipFile

import numpy as np

from research.open_reading import reserve as r, grade as prior, emit as previous
from . import actions, calibrate, emit, sources, study as s
from .study import c, old

DETAIL = "grades.jsonl.gz"
GROUPS = (*s.SUBJECTS, "retained_en", "retained_zh")
M = 10000


def unseal(log):
    plan = s.read("reservation", log["reservation"])
    cut = s.read("calibration", log["calibration"])
    exported = s.read("export", log["export"])
    assert (
        exported["reservation"] == cut["reservation"] == log["reservation"]
        and cut["export"] == log["export"]
    )
    assert calibrate.select(list(s.rows(cut, calibrate.LOG))) == (
        cut["metrics"],
        cut["cut"],
    )
    assert cut["cut"] == log["cut"]
    c.verify({s.W / k: v for k, v in exported["files"].items()})
    cases = emit.cases(plan)
    assert len(cases) == log["cases"]
    archive = emit.material(plan)
    old_plan = old.read("reservation", s.PAGES)
    all_outputs = list(s.rows(log, emit.LOG))
    cells = literal = repeats = n = 0
    with ZipFile(archive["fresh"]) as a, ZipFile(archive["previous"]) as b, ZipFile(
        s.file(log, emit.INK)
    ) as ink:
        x, y = (prior.Ink(old_plan, k, ink) for k in (a, b))
        for label, record in zip(cases, all_outputs, strict=True):
            assert label == record["case"]
            verify = y if label["source"].startswith("retained_") else x
            p, q = label["p"], label["q"]
            result = dict(record, arm="print", inputs=["i" + p, "i" + q])
            length, count = verify.check(
                result, dict(photo=p, passage=""), dict(png=q, text="")
            )
            cells += length
            literal += count
            n += 1
            assert record["decision"] == actions.actions(record, log["cut"])
        blobs = x.checked | y.checked
        assert len(blobs) == len(ink.namelist()) == log["packets"] and set(
            ink.namelist()
        ) == {k + ".eqr" for k in blobs}
        repeats = x.figures + y.figures - len(blobs)
    # Access targets only after every requested language and packet is complete.
    detail = list(s.rows(plan, sources.REFERENCES))
    fresh_count = len(detail)
    old_out = old.read("outputs", s.OLD_OUTPUT)
    base = {
        (z["pid"], z["side"]): z
        for z in old.rows(old_out, previous.LOG)
        if z["arm"] == "print"
    }
    assert (
        old_out["reservation"] == s.PAGES
        and len(base) == 512
        and old_out["export"] == s.EXPORTED
    )
    same = Counter()
    for page in old.rows(old_plan, r.REFERENCES):
        for side, query in enumerate(page["values"]):
            position = len(detail)
            new = all_outputs[position]
            case = new["case"]
            record = base[page["pid"], side]
            assert (
                record["query"] == query["id"]
                and record["group"] == case["group"]
                and record["inputs"] == ["i" + case["p"], "i" + case["q"]]
                and case["uid"] == sources.rank("retention", page["pid"], side)
            )
            fields = (
                "status",
                "p",
                "q",
                "runs",
                "first",
                "end",
                "logMass",
                "answer",
                "source",
                "view",
                "packet",
                "stage",
                "error",
            )
            for k in fields:
                if record.get(k) != new.get(k):
                    same[k] += 1
            if any(record.get(k) != new.get(k) for k in fields):
                same["different"] += 1
            detail.append(dict(**case, yes=True, gold=query["gold"]))
    assert len(detail) == len(all_outputs) == fresh_count + 512
    scored = []
    for x, y in zip(detail, all_outputs, strict=True):
        assert all(x[k] == v for k, v in y["case"].items())
        exact = (
            bool(prior.judge(y.get("answer"), x["gold"], x["lang"])["exact"])
            if x["yes"]
            else False
        )
        scored.append(
            dict(
                **y["case"],
                yes=x["yes"],
                exact=exact,
                valid=y["status"] == "chosen",
                decision=y["decision"],
                support=y.get("support"),
                logMass=y.get("logMass"),
                packet=y.get("packet"),
                latency_ms=y["ms"],
                reading_ms=y.get("read_ms"),
            )
        )
    return scored, dict(
        cases=n,
        cells=cells,
        literal=literal,
        repeated=repeats,
        retention_checked=512,
        changes=dict(same),
    )


def ratio(x, y):
    return float(x / y) if y else None


def estimate(influence, units):
    point = units.sum(axis=0, dtype=np.float64)
    resamples = influence @ units
    if (resamples[:, 1] == 0).any() or point[1] == 0:
        raise ValueError("Unsupported cluster interval")
    variation = resamples[:, 0] / resamples[:, 1]
    return dict(
        value=float(point[0] / point[1]),
        ci=list(map(float, np.quantile(variation, [0.025, 0.975]))),
    )


def report(data, name):
    paired = name in s.ORIGINS
    external = name == "external"
    full = paired or external
    yes = np.array([x["yes"] for x in data], bool)
    valid = np.array([x["valid"] for x in data], bool)
    correct = np.array([x["exact"] for x in data], bool)
    if not len(data) or not yes.sum() or (full and yes.all()):
        return dict(n=len(data), eligible=False)
    ids = sorted({x["group"] for x in data})
    index = {v: i for i, v in enumerate(ids)}
    g = np.array([index[x["group"]] for x in data])
    pairs = defaultdict(list)
    for j, x in enumerate(data):
        pairs[x["pair"]].append(j)
    if paired:
        assert all(
            len(a) == 2 and yes[a].sum() == 1 and len(set(g[a])) == 1
            for a in pairs.values()
        )
        assert all(len({data[i]["p"] for i in a}) == 1 for a in pairs.values())
    if external:
        assert len(ids) == len(data)
    law = np.random.Generator(np.random.PCG64(s.SEED))
    res = np.zeros((M, len(ids)))
    for sel in [g[yes], g[~yes]] if external else [np.arange(len(ids))]:
        res[:, sel] = law.multinomial(len(sel), [1 / len(sel)] * len(sel), size=M)

    def compare(values, weight):
        sums = np.zeros((len(ids), 2))
        np.add.at(sums, g, np.column_stack([values, weight]))
        return estimate(res, sums)

    success = {}
    assigned = {}
    units = {}
    one = np.ones(len(data))
    for k in actions.POLICIES:
        answers = np.array([x["decision"][k] is True for x in data])
        assert not (answers & ~valid).any()
        win = (correct & answers) | (~yes & valid & ~answers)
        a = int((win & yes).sum())
        b = int((win & ~yes).sum())
        success[k] = win.astype(float)
        both = np.zeros(len(data))
        if paired:
            for js in pairs.values():
                both[js] = float(win[js].all())
        assigned[k] = both
        units[k] = dict(
            answers=int(answers.sum()),
            accepted_correct=a,
            correct_declines=b,
            positive_rate=ratio(a, yes.sum()),
            decline_rate=ratio(b, (~yes).sum()),
            retained=ratio(a, correct.sum()),
            coverage=ratio(answers.sum(), len(yes)),
            precision=ratio(a, answers.sum()),
            pairs=int(both.sum()) // 2 if paired else None,
            balanced=float(0.5 * (a / yes.sum() + b / (~yes).sum())) if full else None,
        )
    comparisons = {}
    for k in actions.POLICIES:
        if k == "support":
            continue
        diff = success["support"] - success[k]
        factor = (
            0.5 * len(data) * np.where(yes, 1 / yes.sum(), 1 / (~yes).sum())
            if full
            else one
        )
        comparisons[k] = dict(
            positive=compare(diff * yes, yes),
            balanced=compare(factor * diff, one) if full else None,
            negative=compare(diff * (~yes), ~yes) if full else None,
            pair=compare(assigned["support"] - assigned[k], one) if paired else None,
            gains=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
        )
    return dict(
        n=len(data),
        titles=len(ids),
        eligible=True,
        valid=int(valid.sum()),
        yes=int(yes.sum()),
        negative=int((~yes).sum()),
        policies=units,
        support_minus=comparisons,
        latency_s=sum(r["latency_ms"] for r in data) / 1000,
        median_ms=float(np.median([r["latency_ms"] for r in data])),
    )


def decide(r, verification):
    checks = {"unchanged": not verification["changes"]}
    for name in GROUPS:
        doc = r[name]
        if not doc["eligible"]:
            checks["available_" + name] = False
            continue
        if name in s.ORIGINS:
            checks["paired_" + name] = doc["yes"] >= 64
            checks["balanced_" + name] = (
                doc["support_minus"]["all"]["balanced"]["ci"][0] > 0
            )
            delta = doc["support_minus"]["logMass"]["pair"]
            checks["pair_gain_" + name] = (
                delta["ci"][0] > 0 if name == "en" else delta["value"] >= 0
            )
        elif name == "external":
            checks["external"] = (
                min(doc["yes"], doc["negative"]) >= 64
                and doc["support_minus"]["all"]["balanced"]["value"] >= 0
            )
        else:
            checks["keep_" + name] = (
                doc["policies"]["support"]["retained"] or 0
            ) >= 0.85
    return dict(checks=checks, optional=all(checks.values()))


def main(pin):
    t, b = s.begin(
        "score",
        s.R / "grade.py",
        s.R / "sources.py",
        s.R / "actions.py",
        s.R / "calibrate.py",
        s.R / "emit.py",
        old.R / "grade.py",
        old.R / "reserve.py",
        old.R / "corpus.py",
        *s.TILES,
        c.check(old.path("outputs"), s.OLD_OUTPUT),
        c.check(s.path("outputs"), pin),
    )
    log = s.read("outputs", pin)
    records, verify = unseal(log)
    outcomes = {k: report([r for r in records if r["source"] == k], k) for k in GROUPS}
    decision = decide(outcomes, verify)
    print(verify, decision, flush=True)
    files = {DETAIL: c.rows(s.W / DETAIL, records)}
    s.finish(
        "score",
        t,
        b,
        outputs=pin,
        files=files,
        cut=log["cut"],
        results=outcomes,
        verification=verify,
        decision=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
