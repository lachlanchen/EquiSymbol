"""Score original ink, spelling, abstention and matched single-request time."""

from __future__ import annotations
from collections import defaultdict
import sys
from time import perf_counter
import numpy as np
from research.visual_evidence import stats
from research.stream_legend import write, sha
from research.stream_exam_kit import load_rows, save_rows
from . import source as c, emit as e, seal
from .seal import prior


OUT = c.OUT / "grade.json"
LEDGER = c.PRIVATE / "grade.gz"
SPEED = c.PRIVATE / "paired.gz"
REPS = 10000
SEEDS = {
    "en": 20270124,
    "zh": 20270125,
    "transfer": 20270126,
    "speed_en": 20270127,
    "speed_zh": 20270128,
}
VIEWS = ("clean", "jpeg")
BASELINE = "confidence"
CANDIDATE = "separated"
ARMS = e.POLICIES


def labels(rel, src):
    docs = prior.labels({"bindings": rel["bindings"]["old"]})
    xx = load_rows(c.PRIVATE / "transfer.gz", src["files"]["transfer.gz"])
    yy = load_rows(c.PRIVATE / "references.gz", src["files"]["references.gz"])
    for x, y in zip(xx, yy, strict=True):
        key = x["id"]
        assert key == y["id"] and key not in docs
        assert x["group"] == y["group"] and x["domain"] == y["domain"]
        docs[key] = dict(
            kind="transfer",
            domain=y["domain"],
            group=y["group"],
            language="zh",
            id=key,
            passage=e.pictures.rawsha(x["passage"].encode()),
            absent=y["absent"],
            sites=y["sites"],
            overlap={"question": y["prior_question"], "passage": y["prior_passage"]},
            answers={},
        )
    return docs


def collapsed(text):
    return "".join(text.split()) if text is not None else ""


def listed(p, targets):
    return sorted(set(collapsed(p[i:j]) for i, j in targets))


def grade(row, marks, p, sites):
    if row["failure"] is not None:
        return {
            k: dict(failure=row["failure"], accepted=False, exact=False, spelled=False)
            for k in ARMS
        }
    found = marks.covered(row["boxes"])
    exact = bool(found) and any(
        found == (set(range(i, j)) & marks.visible) for i, j in sites
    )
    spelled = bool(collapsed(row["spelling"])) and collapsed(row["spelling"]) in listed(
        p, sites
    )
    assert set(row["decisions"]) == set(ARMS)
    return {
        k: dict(failure=None, accepted=chosen, exact=exact, spelled=spelled)
        for k, chosen in row["decisions"].items()
    }


def paintings(bound, src):
    fonts = {k: c.sources.printing.Print(k) for k in ("en", "zh")}
    creative = c.Lines()
    for kind, lang, v, p, raw, questions in e.documents(bound, src):
        paper, layout = (creative if kind == "transfer" else fonts[lang]).print(p)
        assert c.encode(paper, v) == raw and len(layout) == len(p)
        marks = prior.Marks(layout, paper.size)
        yield kind, v, p, questions, marks


def join(rel, src):
    docs = labels(rel, src)
    measured = {r["id"] for r in e.panel(src)}
    study = {}
    records = seal.rows("compact", rel["packages"])
    for kind, v, p, questions, marks in paintings(rel["bindings"], src):
        for q in questions:
            r = next(records)
            id_ = q["id"]
            doc = docs[id_]
            assert (
                r["id"] == id_
                and kind == doc["kind"]
                and v == r["view"]
                and v not in doc["answers"]
            )
            assert doc["absent"] == (not doc["sites"]) and all(
                0 <= a < b <= len(p) and b - a <= 96 for a, b in doc["sites"]
            )
            doc["answers"][v] = grade(r, marks, p, doc["sites"])
            if v == "clean" and id_ in measured:
                study[id_] = listed(p, doc["sites"])
    assert next(records, None) is None
    assert set(study) == measured and all(
        set(r["answers"]) == ({"clean"} if r["kind"] == "transfer" else set(VIEWS))
        for r in docs.values()
    )
    return list(docs.values()), study


def groups(rows, views):
    return dict(
        n=len(rows),
        families=len({r["group"] for r in rows}),
        pages=len({r["passage"] for r in rows}),
        views={v: {k: stats.totals(rows, v, k) for k in ARMS} for v in views},
    )


def resample(rows, seed, reps, *, stratify=False, group="group"):
    # Row zero is the observed set. Every subsequent draw uses replacement.
    strata = defaultdict(set)
    for r in rows:
        strata[r["domain"] if stratify else ""].add(r[group])
    rng = np.random.default_rng(seed)
    addresses = {}
    weights = []
    for key, pages in sorted(strata.items()):
        for page in sorted(pages):
            assert page not in addresses
            addresses[page] = len(addresses)
        n = len(pages)
        part = np.ones((reps + 1, n), dtype=np.float64)
        for a in range(1, reps + 1, 256):
            m = min(256, reps + 1 - a)
            ids = rng.integers(n, size=(m, n)) + np.arange(m)[:, None] * n
            part[a : a + m] = np.bincount(ids.flatten(), minlength=n * m).reshape(m, n)
        assert np.all(part.sum(1) == n)
        weights.append(part)
    return addresses, np.concatenate(weights, axis=1)


def event(answer, absent):
    q = stats.indicators(answer)
    return np.array(
        [
            q["exact"] and not absent,
            q["spelled"] and not absent,
            q["declined"] and absent,
            q["failed"],
        ],
        dtype=np.int64,
    )


def paired(records, v, pairs, index, draws):
    nums = np.zeros((len(index), 3 + 5 * len(ARMS)))
    for r in records:
        line = nums[index[r["group"]]]
        line[int(r["absent"])] += 1
        for j, k in enumerate(ARMS):
            line[3 + 5 * j : 7 + 5 * j] += event(r["answers"][v][k], r["absent"])
    for a, b in pairs:
        line = nums[index[a["group"]]]
        assert a["group"] == b["group"]
        line[2] += 1
        for j, k in enumerate(ARMS):
            p = stats.indicators(a["answers"][v][k])
            n = stats.indicators(b["answers"][v][k])
            line[7 + 5 * j] += int(p["exact"] and n["declined"])
    combined = draws @ nums
    pos, neg, npair, *_ = combined.T
    arms = {}
    summary = {}
    for j, k in enumerate(ARMS):
        hit, spelled, declined, failed, both = combined[:, 3 + 5 * j : 8 + 5 * j].T
        refusal = stats.fraction(declined, neg)
        exact = stats.fraction(hit, pos)
        spelling = stats.fraction(spelled, pos)
        arms[k] = dict(
            location=exact,
            spelling=spelling,
            refused=refusal,
            utility=0.5 * (exact + refusal),
            balanced_spelling=0.5 * (spelling + refusal),
            both=stats.fraction(both, npair),
            retention=stats.fraction(hit, combined[:, 3]),
        )
        summary[k] = dict(
            locations=int(hit[0]),
            spellings=int(spelled[0]),
            refusals=int(declined[0]),
            failures=int(failed[0]),
            pairs=int(both[0]),
            **{t: stats.interval(x) for t, x in arms[k].items()},
        )
    delta = {
        k: {t: stats.interval(arms[CANDIDATE][t] - a) for t, a in arms[k].items()}
        for k in ARMS
        if k != CANDIDATE
    }
    return dict(
        positive=int(pos[0]),
        negative=int(neg[0]),
        pairs=int(npair[0]),
        methods=summary,
        minus=delta,
    )


def lower(value, floor=0):
    return bool(value["ci"] and value["ci"][0] > floor)


def passed(value, minimum):
    return value is not None and value >= minimum


def assess(records, cohort, reps=REPS):
    external = cohort == "transfer"
    views = ("clean",) if external else VIEWS
    rows = (
        [r for r in records if r["kind"] == "transfer"]
        if external
        else [r for r in records if r["kind"] == "dev" and r["language"] == cohort]
    )
    remain = [
        r for r in records if r["kind"] == "retention" and r["language"] == cohort
    ]
    pairs = list(stats.pairings(rows))
    index, draws = resample(rows, SEEDS[cohort], reps, stratify=external)
    detail = {v: paired(rows, v, pairs, index, draws) for v in views}
    checks = {}
    main = groups(rows, views)
    unique = groups([r for r in rows if not any(r["overlap"].values())], views)
    retention = groups(remain, views) if not external else None
    for v in views:
        z = detail[v]
        assert z["pairs"] == len(pairs)
        for k in ARMS:
            for source, target in (
                ("utility", "balanced_site"),
                ("balanced_spelling", "balanced_spelled"),
            ):
                assert z["methods"][k][source]["value"] == main["views"][v][k][target]
        ours = z["methods"][CANDIDATE]
        checks[v + "_beats_confidence"] = lower(z["minus"][BASELINE]["utility"])
        checks[v + "_retains_hits"] = passed(ours["retention"]["value"], 0.9)
        checks[v + "_declines"] = passed(ours["refused"]["value"], 0.2)
        if cohort == "en":
            checks[v + "_paired"] = lower(z["minus"][BASELINE]["both"])
        if retention:
            policy = retention["views"][v]
            base = policy["always"]["positive"].get("exact", 0)
            checks[v + "_retention"] = bool(
                base and policy[CANDIDATE]["positive"]["exact"] * 10 >= base * 9
            )
    transfer = (
        {k: groups([r for r in rows if r["domain"] == k], views) for k in c.GROUPS}
        if external
        else None
    )
    return dict(
        summary=main,
        retention=retention,
        previously_unmatched=unique,
        domains=transfer,
        pairs=len(pairs),
        intervals=detail,
        checks=checks,
        passed=all(checks.values()),
    )


def speed_records(rel, src, references):
    short = seal.rows("reader", rel["packages"])
    large = seal.rows("general", rel["packages"])
    result = []
    for x, y, case in zip(short, large, e.panel(src), strict=True):
        assert x["id"] == y["id"] == case["id"] and x["image"] == y["image"]
        refs = references[x["id"]]
        # Neither a failure nor a cap may count as a correct refusal.
        answer = y.get("record", {})
        stop = answer.get("stop")
        text = answer.get("text")
        proper = bool(answer.get("valid") and not y["failure"])
        decline = bool(proper and text.strip() == "?")
        release = bool(not x["failure"] and x["decisions"][CANDIDATE])
        reader_hit = bool(
            release
            and collapsed(x.get("spelling")) in refs
            and collapsed(x.get("spelling"))
        )
        general_hit = bool(
            proper and not decline and collapsed(text) in refs and collapsed(text)
        )
        reader_no = bool(not x["failure"] and not release)
        result.append(
            dict(
                id=case["id"],
                language=case["language"],
                domain=case["domain"],
                page=case["page"],
                absent=not refs,
                reader=float(x["elapsed"]),
                general=float(y["elapsed"]),
                capped=stop == "cap",
                complete=proper,
                reader_hit=reader_hit,
                reader_no=reader_no,
                reader_failed=bool(x["failure"]),
                general_hit=general_hit,
                general_no=decline,
                general_failed=bool(y["failure"]),
                general_wide=bool(proper and text.strip() == "？"),
            )
        )
    return result


def speed_summary(records, lang, reps=REPS):
    rows = [r for r in records if r["language"] == lang]
    loc, draws = resample(
        rows, SEEDS["speed_" + lang], reps, stratify=lang == "zh", group="page"
    )
    assert len(rows) == 2 * len(loc)
    both = {}
    checks = {}
    for label, exclude in (("full", False), ("uncapped", True)):
        table = np.zeros((len(loc), 8))
        cases = [r for r in rows if not (exclude and r["capped"])]
        for r in cases:
            a = r["absent"]
            table[loc[r["page"]]] += np.asarray(
                [
                    not a,
                    a,
                    r["reader"],
                    r["general"],
                    r["reader_hit"] and not a,
                    r["reader_no"] and a,
                    r["general_hit"] and not a,
                    r["general_no"] and a,
                ]
            )
        z = draws @ table
        p, n, tr, tg, rh, rn, gh, gn = z.T
        reader = 0.5 * (stats.fraction(rh, p) + stats.fraction(rn, n))
        generator = 0.5 * (stats.fraction(gh, p) + stats.fraction(gn, n))
        gain = stats.interval(reader - generator)
        ratio = stats.interval(stats.fraction(tg, tr))
        checks[label + "_speed"] = lower(ratio, 100)
        if not exclude:
            checks["quality"] = gain["ci"] is not None and gain["ci"][0] >= -0.05
        both[label] = dict(
            questions=len(cases),
            positive=int(p[0]),
            negative=int(n[0]),
            reader=dict(
                hits=int(rh[0]),
                refusals=int(rn[0]),
                seconds=float(tr[0]),
                balanced=stats.interval(reader),
            ),
            general=dict(
                hits=int(gh[0]),
                refusals=int(gn[0]),
                seconds=float(tg[0]),
                balanced=stats.interval(generator),
            ),
            ratio=ratio,
            reader_minus_general=gain,
        )
    return dict(
        pages=len(loc),
        counts={
            k: sum(r[k] for r in rows)
            for k in (
                "complete",
                "capped",
                "reader_failed",
                "general_failed",
                "general_wide",
            )
        },
        **both,
        checks=checks,
        passes=all(checks.values()),
    )


def decision(tasks, speed, identity):
    assert set(tasks) == {"en", "zh", "transfer"} and set(speed) == {"en", "zh"}
    exposure = all(
        lower(z["minus"]["all"]["utility"]) for z in tasks["en"]["intervals"].values()
    )
    return dict(
        promote=bool(identity and all(r["passed"] for r in tasks.values())),
        repeatable=bool(identity),
        exposure=exposure,
        hundredfold=bool(identity and all(r["passes"] for r in speed.values())),
    )


def scripts():
    return c.ENGINE(
        c.HERE / "grade.py",
        "research/visual_evidence/stats.py",
        "research/answer_transfer/verify.py",
        "research/visual_evidence/grade.py",
    )


def main(pin):
    t = perf_counter()
    root = c.bounds(8, False)
    if any(x.exists() for x in (OUT, LEDGER, SPEED)):
        raise FileExistsError("Existing grade")
    code = scripts()
    meta = seal.verify(pin)
    sources = c.verify(meta["source"], targets=True)
    records, answers = join(meta, sources)
    costs = speed_records(meta, sources, answers)
    tasks = {k: assess(records, k) for k in ("en", "zh", "transfer")}
    assert tasks["en"]["pairs"] == 3644 and tasks["zh"]["pairs"] == 3
    comparison = {k: speed_summary(costs, k) for k in ("en", "zh")}
    gates = decision(tasks, comparison, meta["checks"]["reader"]["passed"])
    ledger = save_rows(LEDGER, records)
    timing = save_rows(SPEED, costs)
    assert scripts() == code and meta == seal.verify(pin)
    charge = c.receipt(root, t)
    assert charge["seconds"] < 3600 and not charge["swap_bytes"]
    write(
        OUT,
        dict(
            seal=pin,
            ledger=ledger,
            timings=timing,
            code=code,
            seeds=SEEDS,
            draws=REPS,
            tasks=tasks,
            speed=comparison,
            decision=gates,
            cost=charge,
        ),
    )
    print(gates, charge, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
