"""Score a right location and a justified refusal independently of spelling."""

import sys
import numpy as np
from research.quote_or_silence import grade as ref
from research.visual_evidence import stats, pictures
from . import seal, study as s, write as w
from .study import c, q

ITEMS = "items.jsonl.gz"
CLOCK = "times.jsonl.gz"


def bindings():
    return [
        s.R / "grade.py",
        s.path("seal"),
        q.HERE / "grade.py",
        "research/visual_evidence/stats.py",
        c.check(q.OUT / "grade.json", s.GRADE),
        *seal.files(),
    ]


def inputs(pin):
    stamp = s.read("seal", pin)
    assert stamp["verified"]
    data = s.read("write", stamp["write"])
    assert stamp["native"] == data["files"]
    for name in data["files"]:
        s.file(data, name)
    s.file(stamp, seal.ACTIONS)
    bound, src = s.previous()
    seal.archive(bound)
    return stamp, data, bound, src


def truth(bound, src):
    # Use the two development populations and the old M2QA collection only.
    release = pictures.verify(bound["bindings"]["old"]["views"])
    base = pictures.eligibility(release["population"])
    name = "dev.labels.gz"
    bank = {}
    stream = ref.load_rows(q.sources.PRIVATE / name, base["private"][name])
    for row, label in zip(pictures.inputs(base), stream, strict=True):
        i = row["id"]
        assert i == label["id"] and i not in bank
        bank[i] = dict(
            kind="dev",
            id=i,
            language=row["language"],
            group=row["group"],
            passage=c.digest(row["passage"]),
            absent=label["absent"],
            overlap=label["overlap"],
            sites=label["sites"],
            answers={},
        )
    assert len(bank) == 9285
    fst = ref.load_rows(q.PRIVATE / "transfer.gz", src["files"]["transfer.gz"])
    snd = ref.load_rows(q.PRIVATE / "references.gz", src["files"]["references.gz"])
    for x, y in zip(fst, snd, strict=True):
        i = x["id"]
        assert i == y["id"] and i not in bank and x["group"] == y["group"]
        bank[i] = dict(
            kind="transfer",
            id=i,
            language="zh",
            group=x["group"],
            domain=x["domain"],
            passage=c.digest(x["passage"]),
            absent=y["absent"],
            sites=y["sites"],
            overlap={"question": y["prior_question"], "passage": y["prior_passage"]},
            answers={},
        )
    assert len(bank) == 13745
    return bank


def layout(bound, src):
    font = {k: q.sources.printing.Print(k) for k in ("en", "zh")}
    m2 = q.Lines()
    for kind, lang, v, p, raw, asks in w.documents(bound, src):
        page, positions = (m2 if kind == "transfer" else font[lang]).print(p)
        assert q.encode(page, v) == raw and len(p) == len(positions)
        ink = ref.prior.Marks(positions, page.size)
        for item in asks:
            yield item["id"], v, p, ink


def grade(stamp, data, bound, src):
    bank = truth(bound, src)
    references = {}
    selection = {r["id"] for r in w.orig.panel(src)}
    release = s.rows(data, w.names("full")[0])
    actions = s.rows(stamp, seal.ACTIONS)
    for (key, v, p, ink), row, a in zip(
        layout(bound, src), release, actions, strict=True
    ):
        item = bank[key]
        assert (
            key == row["id"] == a["id"]
            and v == row["view"] == a["view"]
            and v not in item["answers"]
        )
        sites = item["sites"]
        assert item["passage"] == row["passage"] and item["absent"] == (not sites)
        if v == "clean" and key in selection:
            references[key] = ref.listed(p, sites)
        if row["failure"]:
            assert a["decision"] is None
            item["answers"][v] = dict(
                failure=row["failure"],
                exact=False,
                spelled=False,
                accepted={k: False for k in seal.POLICIES},
            )
        else:
            flags = a["decision"]["flags"]
            assert flags["paired"] == row["decision"]["paired"]["accepted"]
            found = ink.covered(row["boxes"])
            exact = bool(found) and any(
                found == set(range(i, j)) & ink.visible for i, j in sites
            )
            spelling = ref.collapsed(row["spelling"])
            spelling_ok = bool(spelling) and spelling in ref.listed(p, sites)
            item["answers"][v] = dict(
                failure=None, exact=exact, spelled=spelling_ok, accepted=flags
            )
    assert set(references) == selection
    assert sum(len(r["answers"]) for r in bank.values()) == w.RUNS["full"]
    return list(bank.values()), references


def indicators(r, v, key):
    a = r["answers"][v]
    absent = r["absent"]
    good = not a["failure"]
    show = good and a["accepted"][key]
    return [
        int(not absent and show and a["exact"]),
        int(not absent and show and a["spelled"]),
        int(absent and good and not show),
        int(not good),
        int(show),
    ]


def measure(rows, v, pairs, idx, draw):
    group = np.zeros((len(idx), 3 + 6 * len(seal.POLICIES)))
    for row in rows:
        u = group[idx[row["group"]]]
        u[int(row["absent"])] += 1
        for i, k in enumerate(seal.POLICIES):
            u[3 + i * 6 : 8 + i * 6] += indicators(row, v, k)
    for pos, neg in pairs:
        u = group[idx[pos["group"]]]
        u[2] += 1
        for i, k in enumerate(seal.POLICIES):
            u[8 + i * 6] += indicators(pos, v, k)[0] * indicators(neg, v, k)[2]
    results = draw @ group
    p, a, pairs = results[:, :3].T
    totals = {}
    metrics = {}
    for i, k in enumerate(seal.POLICIES):
        hit, spelled, declined, failures, released, joint = results[
            :, 3 + i * 6 : 9 + i * 6
        ].T
        x = stats.fraction(hit, p)
        y = stats.fraction(declined, a)
        z = stats.fraction(spelled, p)
        metrics[k] = dict(
            location=x,
            refused=y,
            spelling=z,
            retention=stats.fraction(hit, results[:, 3]),
            utility=(x + y) * 0.5,
            balanced_spelling=(z + y) * 0.5,
            both=stats.fraction(joint, pairs),
            precision=stats.fraction(hit, released),
            response=stats.fraction(released, p + a),
        )
        totals[k] = dict(
            locations=int(hit[0]),
            spellings=int(spelled[0]),
            refusals=int(declined[0]),
            pairs=int(joint[0]),
            failures=int(failures[0]),
            released=int(released[0]),
            **{m: stats.interval(values) for m, values in metrics[k].items()},
        )
    delta = {
        k: {
            m: stats.interval(metrics["paired"][m] - series)
            for m, series in values.items()
        }
        for k, values in metrics.items()
        if k != "paired"
    }
    return dict(
        positive=int(p[0]),
        negative=int(a[0]),
        pairs=int(pairs[0]),
        methods=totals,
        minus=delta,
    )


def experiments(records, baseline):
    result = {}
    for group in ("en", "zh", "transfer"):
        rows = [
            r
            for r in records
            if (r["language"] if r["kind"] == "dev" else "transfer") == group
        ]
        external = group == "transfer"
        pairs = list(stats.pairings(rows))
        idx, draw = ref.resample(rows, ref.SEEDS[group], ref.REPS, stratify=external)
        detail = {}
        for v in ("clean",) if external else ref.VIEWS:
            panel = measure(rows, v, pairs, idx, draw)
            prior = baseline["tasks"][group]["intervals"][v]
            for k in ("always", "confidence", "separated"):
                for attr, value in prior["methods"][k].items():
                    assert value == panel["methods"][k][attr], (k, attr)
            detail[v] = panel
        result[group] = dict(
            n=len(rows),
            families=len(idx),
            unmatched=sum(not any(r["overlap"].values()) for r in rows),
            views=detail,
        )
    return result


def criteria(results):
    retained = []
    default = []
    gain = []
    for key, panel in results.items():
        for _, rec in panel["views"].items():
            m = rec["methods"]["paired"]
            d = rec["minus"]

            def lower(k, t):
                return ref.lower(d[k][t])

            if key != "zh":
                gain.append(lower("single", "both"))
            retained.append(
                m["retention"]["value"] >= 0.5
                and m["refused"]["value"] >= 0.25
                and d["separated"]["utility"]["value"] > 0
                and (key != "en" or lower("separated", "utility"))
            )
            default.append(
                lower("decline", "utility")
                and lower("confidence", "utility")
                and lower("confidence_cal", "utility")
            )
    return dict(
        pair_learning=all(gain),
        optional=all(retained),
        automatic=all(retained + default),
    )


def compare(data, bound, src, answers, baseline):
    prev = ref.speed_records(bound, src, answers)
    assert all(ref.speed_summary(prev, k) == baseline["speed"][k] for k in ("en", "zh"))
    cases = []
    for r, new in zip(prev, s.rows(data, w.names("time")[0]), strict=True):
        assert r["id"] == new["id"]
        released = not new["failure"] and new["decision"]["paired"]["accepted"]
        spelling = ref.collapsed(new.get("spelling"))
        d = dict(
            r,
            reader=float(new["elapsed"]),
            reader_failed=bool(new["failure"]),
            reader_hit=bool(released and spelling and spelling in answers[r["id"]]),
            reader_no=bool(not new["failure"] and not released),
        )
        cases.append(d)
    return cases, {k: ref.speed_summary(cases, k) for k in ("en", "zh")}


def main(pin):
    t, b = s.begin("result", *bindings())
    stamp, data, bound, src = inputs(pin)
    records, answers = grade(stamp, data, bound, src)
    baseline = c.read(q.OUT / "grade.json", s.GRADE)
    tasks = experiments(records, baseline)
    samples, speed = compare(data, bound, src, answers, baseline)
    rules = criteria(tasks)
    print(rules, flush=True)
    s.end(
        "result",
        t,
        b,
        seal=pin,
        tasks=tasks,
        speed=speed,
        decision=rules,
        files={
            ITEMS: c.rows(s.W / ITEMS, records),
            CLOCK: c.rows(s.W / CLOCK, samples),
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
